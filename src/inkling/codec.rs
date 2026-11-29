//! Inkling-2-Mini HGN store codecs.
//!
//! The author pack `peonist-ai/halogen-inkling-2-mini` keeps the vendor
//! NVFP4/MXFP8 expert payloads (repacked for GPU streaming) and RTN-quantizes
//! attention projections. These functions reproduce those stores.

use anyhow::{bail, ensure, Result};
use half::bf16;

/// HGN store codes used by the Inkling preview pack.
pub const CODE_BF16: u32 = 0;
pub const CODE_F32: u32 = 1;
pub const CODE_MXFP8: u32 = 30;
pub const CODE_NVFP4: u32 = 31;
pub const CODE_Q8G32: u32 = 32;
pub const CODE_Q6G32: u32 = 33;

/// Stock `outer_scale_denominator` (= 448 * 6).
pub const NVFP4_DENOM: f32 = 2688.0;
/// NVFP4 tile: 4 E4M3 scales then 32 code bytes (64 packed values).
const NVFP4_SCALE_TILE: usize = 4;
/// Author-matched candidate divisors for the Q8G32 absmax search.
const Q8G32_T_GRID: [f32; 4] = [127.0, 124.0, 121.0, 118.0];
/// E2M1 magnitudes indexed by the low three bits of a nibble.
pub const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

// --- FP8 E4M3FN -----------------------------------------------------------

/// Decode an E4M3FN byte. NaN codes (0x7F/0xFF) decode to 0.
pub fn e4m3_to_f32(b: u8) -> f32 {
    if b & 0x7f == 0x7f {
        return 0.0;
    }
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((b >> 3) & 0xf) as i32;
    let man = (b & 7) as f32;
    let mag = if exp == 0 {
        man / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    };
    sign * mag
}

/// Round-to-nearest-even f32 to E4M3FN, saturating at +-448. Non-finite and
/// zero inputs encode to 0.
pub fn f32_to_e4m3(x: f32) -> u8 {
    if !x.is_finite() || x == 0.0 {
        return 0;
    }
    let sign = if x < 0.0 { 0x80u8 } else { 0 };
    let ax = x.abs();
    let min_normal = 2f32.powi(-6);
    let mag = if ax < min_normal {
        // Subnormal: step 2^-9; rounding to 8 becomes the smallest normal.
        (ax * 512.0).round_ties_even() as u8
    } else {
        let e = exponent(ax);
        let frac = ax / 2f32.powi(e) - 1.0;
        let mut man = (frac * 8.0).round_ties_even() as i32;
        let mut be = e + 7;
        if man == 8 {
            man = 0;
            be += 1;
        }
        if be > 15 || (be == 15 && man > 6) {
            0x7e
        } else {
            ((be as u8) << 3) | man as u8
        }
    };
    sign | mag
}

/// floor(log2(x)) for a positive normal f32, exact.
fn exponent(x: f32) -> i32 {
    ((x.to_bits() >> 23) & 0xff) as i32 - 127
}

/// ceil(log2(x)) for a positive normal f32, exact.
fn ceil_log2(x: f32) -> i32 {
    let e = exponent(x);
    if x.to_bits() & 0x7f_ffff == 0 {
        e
    } else {
        e + 1
    }
}

/// Nearest E2M1 nibble; ties go to the smaller magnitude (matches the kit).
pub fn f32_to_e2m1(x: f32) -> u8 {
    let ax = x.abs();
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &p) in E2M1.iter().enumerate() {
        let d = (ax - p).abs();
        if d < best_d {
            best = i;
            best_d = d;
        }
    }
    let sign = if x < 0.0 { 8 } else { 0 };
    best as u8 | sign
}

pub fn e2m1_to_f32(n: u8) -> f32 {
    let v = E2M1[(n & 7) as usize];
    if n & 8 != 0 {
        -v
    } else {
        v
    }
}

/// Round-to-nearest-even f32 to BF16 bytes (little-endian).
pub fn f32_to_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// --- NVFP4 (store 31) -----------------------------------------------------

/// Pack vendor NVFP4 expert tensors into HGN store 31.
///
/// `codes`: packed nibbles `[E, M, N/2]`; `scales`: E4M3 `[E, M, N/16]`;
/// `amax`: one f32 per expert; `denom`: `outer_scale_denominator`.
/// Per expert: tiles of 4 scales followed by their 32 code bytes; then a
/// trailer of `E` x f32(`amax/denom`).
pub fn pack_nvfp4(codes: &[u8], scales: &[u8], amax: &[f32], denom: f32) -> Result<Vec<u8>> {
    let experts = amax.len();
    ensure!(experts > 0, "NVFP4 needs at least one expert");
    ensure!(denom.is_finite() && denom != 0.0, "invalid NVFP4 outer scale denominator");
    ensure!(
        codes.len() % experts == 0 && scales.len() % experts == 0,
        "NVFP4 payload is not divisible by the expert count"
    );
    let ce = codes.len() / experts;
    let se = scales.len() / experts;
    ensure!(ce == se * 8, "NVFP4 expects 8 code bytes per scale byte");
    let mut out = Vec::with_capacity(codes.len() + scales.len() + experts * 4);
    for e in 0..experts {
        let ec = &codes[e * ce..(e + 1) * ce];
        let es = &scales[e * se..(e + 1) * se];
        let mut g = 0;
        while g < se {
            let take = (se - g).min(NVFP4_SCALE_TILE);
            out.extend_from_slice(&es[g..g + take]);
            out.extend_from_slice(&ec[g * 8..(g + take) * 8]);
            g += take;
        }
    }
    for &a in amax {
        ensure!(a.is_finite(), "non-finite NVFP4 amax");
        out.extend_from_slice(&nvfp4_outer(a, denom).to_le_bytes());
    }
    Ok(out)
}

fn nvfp4_outer(amax: f32, denom: f32) -> f32 {
    (amax as f64 / denom as f64) as f32
}

/// Store-31 byte length for the logical `[E, M, N]` view.
pub fn nvfp4_payload_len(experts: u64, m: u64, n: u64) -> u64 {
    let values = experts * m * n;
    values / 2 + values / 16 + 4 * experts
}

/// One expert quantized to vendor NVFP4 (codes, scales).
pub struct Nvfp4Expert {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub amax: f32,
}

/// Quantize one `[M, N]` expert matrix to NVFP4 with a per-expert outer scale
/// `amax/denom` and E4M3 group-16 scales (`gmax/6`).
pub fn quantize_nvfp4_expert(values: &[f32], denom: f32) -> Result<Nvfp4Expert> {
    ensure!(!values.is_empty() && values.len() % 16 == 0, "NVFP4 expert length");
    ensure!(values.iter().all(|v| v.is_finite()), "non-finite NVFP4 input");
    let amax = values.iter().fold(0f32, |m, v| m.max(v.abs()));
    let groups = values.len() / 16;
    let mut codes = vec![0u8; values.len() / 2];
    let mut scales = vec![0u8; groups];
    let outer = nvfp4_outer(amax, denom);
    if outer > 0.0 {
        let mut local = [0f32; 16];
        for g in 0..groups {
            let block = &values[g * 16..(g + 1) * 16];
            let mut gmax = 0f32;
            for (l, &v) in local.iter_mut().zip(block) {
                *l = v / outer;
                gmax = gmax.max(l.abs());
            }
            let s = f32_to_e4m3(gmax / 6.0);
            scales[g] = s;
            let mut sd = e4m3_to_f32(s);
            if sd <= 0.0 {
                sd = 1.0;
            }
            for i in 0..8 {
                let lo = f32_to_e2m1(local[2 * i] / sd);
                let hi = f32_to_e2m1(local[2 * i + 1] / sd);
                codes[g * 8 + i] = lo | (hi << 4);
            }
        }
    }
    Ok(Nvfp4Expert { codes, scales, amax })
}

/// Dequantize one vendor NVFP4 expert.
pub fn dequant_nvfp4_expert(codes: &[u8], scales: &[u8], amax: f32, denom: f32) -> Result<Vec<f32>> {
    ensure!(codes.len() == scales.len() * 8, "NVFP4 code/scale mismatch");
    let outer = nvfp4_outer(amax, denom);
    let mut out = Vec::with_capacity(codes.len() * 2);
    for (g, &s) in scales.iter().enumerate() {
        let scale = e4m3_to_f32(s) * outer;
        for &byte in &codes[g * 8..(g + 1) * 8] {
            out.push(e2m1_to_f32(byte & 0xf) * scale);
            out.push(e2m1_to_f32(byte >> 4) * scale);
        }
    }
    Ok(out)
}

// --- MXFP8 (store 30) -----------------------------------------------------

/// MXFP8 store 30: contiguous E4M3 codes then E8M0 block scales (group 32).
pub fn pack_mxfp8(codes: &[u8], scales: &[u8]) -> Result<Vec<u8>> {
    ensure!(!codes.is_empty(), "empty MXFP8 codes");
    ensure!(
        scales.len() * 32 == codes.len(),
        "MXFP8 needs one scale byte per 32 codes"
    );
    let mut out = Vec::with_capacity(codes.len() + scales.len());
    out.extend_from_slice(codes);
    out.extend_from_slice(scales);
    Ok(out)
}

/// Quantize values (any number of complete 32-groups) to MXFP8 codes and
/// E8M0 scales: `scale = 2^ceil(log2(gmax/448))`.
pub fn quantize_mxfp8(values: &[f32]) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(!values.is_empty() && values.len() % 32 == 0, "MXFP8 length");
    ensure!(values.iter().all(|v| v.is_finite()), "non-finite MXFP8 input");
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / 32);
    for block in values.chunks_exact(32) {
        let gmax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (byte, scale) = if gmax > 0.0 {
            let e = ceil_log2(gmax / 448.0).clamp(-127, 127);
            ((e + 127) as u8, 2f32.powi(e))
        } else {
            (0, 1.0)
        };
        scales.push(byte);
        codes.extend(block.iter().map(|&v| f32_to_e4m3(v / scale)));
    }
    Ok((codes, scales))
}

pub fn dequant_mxfp8(codes: &[u8], scales: &[u8]) -> Result<Vec<f32>> {
    ensure!(codes.len() == scales.len() * 32, "MXFP8 code/scale mismatch");
    let mut out = Vec::with_capacity(codes.len());
    for (block, &s) in codes.chunks_exact(32).zip(scales) {
        let scale = 2f32.powi(s as i32 - 127);
        out.extend(block.iter().map(|&c| e4m3_to_f32(c) * scale));
    }
    Ok(out)
}

// --- Q8G32 (store 32) -----------------------------------------------------

/// RTN int8 codes then bf16 scales, group 32 along the flat tensor.
///
/// Per block, pick the scale `bf16(amax/t)`, `t` in {127,124,121,118}, with
/// the lowest squared error; codes are `round_half_even(x/scale)` clamped to
/// [-128, 127]. Error summation follows numpy's 8-lane pairwise order so the
/// result is byte-identical to the kit's `encode_q8g32`.
pub fn encode_q8g32(values: &[f32]) -> Result<Vec<u8>> {
    ensure!(!values.is_empty() && values.len() % 32 == 0, "Q8G32 length must be a multiple of 32");
    let groups = values.len() / 32;
    let mut out = vec![0u8; values.len() + groups * 2];
    let (codes, scales) = out.split_at_mut(values.len());
    for (g, block) in values.chunks_exact(32).enumerate() {
        ensure!(block.iter().all(|x| x.is_finite()), "non-finite Q8G32 input");
        let amax = block.iter().fold(0f32, |m, x| m.max(x.abs()));
        if amax == 0.0 {
            continue;
        }
        let mut best: Option<(f32, u16, [i8; 32])> = None;
        for &t in &Q8G32_T_GRID {
            let sb = bf16::from_f32(amax / t);
            let s = sb.to_f32();
            if !(s > 0.0) {
                continue;
            }
            let mut q = [0i8; 32];
            let mut sq = [0f32; 32];
            for i in 0..32 {
                let v = (block[i] / s).round_ties_even().clamp(-128.0, 127.0);
                q[i] = v as i8;
                let d = block[i] - v * s;
                sq[i] = d * d;
            }
            let err = pairwise_sum32(&sq);
            if best.as_ref().is_none_or(|(e, _, _)| err < *e) {
                best = Some((err, sb.to_bits(), q));
            }
        }
        let Some((_, sb, q)) = best else {
            bail!("Q8G32 scale search failed (block amax {amax:e} underflows bf16)");
        };
        for i in 0..32 {
            codes[g * 32 + i] = q[i] as u8;
        }
        scales[g * 2..g * 2 + 2].copy_from_slice(&sb.to_le_bytes());
    }
    Ok(out)
}

/// numpy `pairwise_sum` for n = 32 (8 accumulators, then a fixed tree).
fn pairwise_sum32(a: &[f32; 32]) -> f32 {
    let mut r = [0f32; 8];
    r.copy_from_slice(&a[..8]);
    for i in (8..32).step_by(8) {
        for j in 0..8 {
            r[j] += a[i + j];
        }
    }
    ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
}

pub fn decode_q8g32(payload: &[u8]) -> Result<Vec<f32>> {
    ensure!(payload.len() % 34 == 0, "Q8G32 payload length");
    let n = payload.len() / 34 * 32;
    let (codes, scales) = payload.split_at(n);
    Ok(codes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let s = bf16::from_le_bytes([scales[i / 32 * 2], scales[i / 32 * 2 + 1]]).to_f32();
            c as i8 as f32 * s
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_roundtrips_every_finite_code() {
        for b in 0u8..=255 {
            if b & 0x7f == 0x7f || b == 0x80 {
                continue;
            }
            assert_eq!(f32_to_e4m3(e4m3_to_f32(b)), b, "code {b:#x}");
        }
    }

    #[test]
    fn e4m3_rounds_half_even_and_saturates() {
        // 1.0625 is halfway between 1.0 (0x38) and 1.125 (0x39): even = 0x38.
        assert_eq!(f32_to_e4m3(1.0625), 0x38);
        // 1.1875 is halfway between 0x39 and 0x3a: even = 0x3a.
        assert_eq!(f32_to_e4m3(1.1875), 0x3a);
        assert_eq!(f32_to_e4m3(300.0), 0x79); // 288: exponent 15 is a valid E4M3FN range
        assert_eq!(f32_to_e4m3(1000.0), 0x7e);
        assert_eq!(f32_to_e4m3(-1000.0), 0xfe);
        // Subnormal that rounds up to the smallest normal.
        assert_eq!(f32_to_e4m3(2f32.powi(-6) * 0.999), 0x08);
    }

    #[test]
    fn e2m1_ties_go_down() {
        assert_eq!(f32_to_e2m1(0.25), 0);
        assert_eq!(f32_to_e2m1(0.75), 1);
        assert_eq!(f32_to_e2m1(5.0), 6);
        assert_eq!(f32_to_e2m1(9.0), 7);
        assert_eq!(f32_to_e2m1(-3.0), 13);
    }

    #[test]
    fn nvfp4_len_matches_author_w13_w2() {
        assert_eq!(nvfp4_payload_len(128, 2304, 2304), 382_206_464);
        assert_eq!(nvfp4_payload_len(128, 2304, 1152), 191_103_488);
    }

    #[test]
    fn nvfp4_tile_layout() {
        let codes = (0u8..32).collect::<Vec<_>>();
        let scales = [10u8, 11, 12, 13];
        let out = pack_nvfp4(&codes, &scales, &[2688.0], 2688.0).unwrap();
        assert_eq!(out.len(), 40);
        assert_eq!(&out[..4], &scales);
        assert_eq!(&out[4..36], codes.as_slice());
        assert_eq!(&out[36..], &1.0f32.to_le_bytes());
    }

    #[test]
    fn nvfp4_partial_tile() {
        // 6 scale groups per expert: one full tile, then a 2-scale tile.
        let codes = (0u8..48).collect::<Vec<_>>();
        let scales = [1u8, 2, 3, 4, 5, 6];
        let out = pack_nvfp4(&codes, &scales, &[1.0], 2688.0).unwrap();
        assert_eq!(&out[36..38], &[5, 6]);
        assert_eq!(&out[38..54], &codes[32..48]);
    }

    #[test]
    fn nvfp4_quantize_roundtrip_error_is_bounded() {
        let values: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.37).sin() * 0.05).collect();
        let q = quantize_nvfp4_expert(&values, NVFP4_DENOM).unwrap();
        let back = dequant_nvfp4_expert(&q.codes, &q.scales, q.amax, NVFP4_DENOM).unwrap();
        let num: f32 = values.iter().zip(&back).map(|(a, b)| (a - b).powi(2)).sum();
        let den: f32 = values.iter().map(|a| a * a).sum();
        assert!((num / den).sqrt() < 0.15, "rel rmse {}", (num / den).sqrt());
        assert_eq!(q.amax, values.iter().fold(0f32, |m, v| m.max(v.abs())));
    }

    #[test]
    fn mxfp8_quantize_roundtrip_error_is_bounded() {
        let values: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.11).cos() * 3.0).collect();
        let (codes, scales) = quantize_mxfp8(&values).unwrap();
        let back = dequant_mxfp8(&codes, &scales).unwrap();
        for (a, b) in values.iter().zip(&back) {
            assert!((a - b).abs() <= a.abs() * 0.07 + 1e-3, "{a} vs {b}");
        }
        assert_eq!(pack_mxfp8(&codes, &scales).unwrap().len(), 256 + 8);
    }

    #[test]
    fn q8g32_roundtrip_and_zero_block() {
        let mut values: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.7).sin()).collect();
        values[32..64].fill(0.0);
        let out = encode_q8g32(&values).unwrap();
        assert_eq!(out.len(), 96 + 6);
        let back = decode_q8g32(&out).unwrap();
        for (a, b) in values.iter().zip(&back) {
            assert!((a - b).abs() < 0.01, "{a} vs {b}");
        }
        assert!(back[32..64].iter().all(|v| *v == 0.0));
    }

    fn lcg(n: usize, seed: u64) -> Vec<u64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s >> 33
            })
            .collect()
    }

    fn sha(b: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(b))
    }

    /// Golden bytes from the kit's numpy `patch_abliterated.encode_q8g32`.
    #[test]
    fn q8g32_matches_kit_python() {
        let values: Vec<f32> = lcg(32 * 256, 7)
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let blk = i / 32;
                if blk % 17 == 5 {
                    return 0.0;
                }
                let e = 110 + ((blk as u64 * 7 + (s & 3)) % 16);
                let bits = (((s >> 31) & 1) << 15 | e << 7 | (s >> 8) & 0x7f) as u16;
                bf16::from_bits(bits).to_f32()
            })
            .collect();
        let out = encode_q8g32(&values).unwrap();
        assert_eq!(out.len(), 8704);
        assert_eq!(sha(&out), "11f71c121bc400f3ca43af262a7571951bb13c17267dcd1f420a3fdf1da8f241");
    }

    /// Golden bytes from the kit's `nvfp4_pack.pack_nvfp4_expert_blob`.
    #[test]
    fn nvfp4_pack_matches_kit_python() {
        let codes: Vec<u8> = lcg(3 * 48, 9).iter().map(|x| *x as u8).collect();
        let scales: Vec<u8> = lcg(18, 11).iter().map(|x| *x as u8).collect();
        let out = pack_nvfp4(&codes, &scales, &[1.5, 2688.0, 0.1], 2688.0).unwrap();
        assert_eq!(out.len(), 174);
        assert_eq!(sha(&out), "9fca192077d21b76fea2b075dff6773d922f7bef17c890dededb33de23f64a7a");
    }
}
