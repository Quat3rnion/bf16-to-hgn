//! End-to-end Inkling repack on a synthetic author pack and checkpoints.

use bf16_to_hgn::inkling::{codec, hgn, repack};
use half::bf16;
use serde_json::json;
use std::{collections::BTreeMap, path::Path};

struct T {
    dtype: &'static str,
    shape: Vec<u64>,
    data: Vec<u8>,
}

fn bf16s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect()
}
fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn wave(n: usize, k: f32, a: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 + 1.0) * k).sin() * a).collect()
}

fn write_st(path: &Path, tensors: &BTreeMap<String, T>) {
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    for (name, t) in tensors {
        let s = body.len();
        body.extend_from_slice(&t.data);
        header.insert(name.clone(), json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [s, body.len()]}));
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(body);
    std::fs::write(path, out).unwrap();
}

/// (name, code, variant, shape, payload)
fn write_hgn(path: &Path, identity: &str, entries: &[(&str, u32, u32, Vec<u64>, Vec<u8>)]) {
    let table_end = 104 + 160 * entries.len() as u64;
    let mut offset = (table_end + 63) / 64 * 64;
    let mut table = Vec::new();
    let mut data = Vec::new();
    for (name, code, variant, shape, payload) in entries {
        let mut e = [0u8; 160];
        e[..name.len()].copy_from_slice(name.as_bytes());
        e[96..100].copy_from_slice(&code.to_le_bytes());
        e[100..104].copy_from_slice(&(shape.len() as u32).to_le_bytes());
        for (i, d) in shape.iter().enumerate() {
            e[104 + i * 8..112 + i * 8].copy_from_slice(&(*d as i64).to_le_bytes());
        }
        e[136..144].copy_from_slice(&offset.to_le_bytes());
        e[144..152].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        e[152..156].copy_from_slice(&hgn::xor32(payload).to_le_bytes());
        e[156..160].copy_from_slice(&variant.to_le_bytes());
        table.extend_from_slice(&e);
        data.push((offset, payload.clone()));
        offset = (offset + payload.len() as u64 + 63) / 64 * 64;
    }
    let last = data.last().unwrap();
    let size = last.0 + last.1.len() as u64;
    let mut file = vec![0u8; size as usize];
    file[..4].copy_from_slice(b"HGN1");
    file[4..8].copy_from_slice(&2u32.to_le_bytes());
    file[8..16].copy_from_slice(&(entries.len() as u64).to_le_bytes());
    file[40..40 + identity.len()].copy_from_slice(identity.as_bytes());
    file[104..104 + table.len()].copy_from_slice(&table);
    for (o, p) in data {
        file[o as usize..o as usize + p.len()].copy_from_slice(&p);
    }
    std::fs::write(path, file).unwrap();
}

const E: usize = 2;
const M: usize = 4;
const N: usize = 64;

/// Stock-like reference checkpoint.
fn reference() -> BTreeMap<String, T> {
    let mut t = BTreeMap::new();
    let p = "model.llm.";
    t.insert(format!("{p}embed.weight"), T { dtype: "BF16", shape: vec![8, 32], data: bf16s(&wave(256, 0.3, 0.1)) });
    t.insert(format!("{p}unembed.weight"), T { dtype: "BF16", shape: vec![4, 64], data: bf16s(&wave(256, 0.2, 0.1)) });
    t.insert(format!("{p}layers.0.attn.wq_du.weight"), T { dtype: "BF16", shape: vec![64, 64], data: bf16s(&wave(4096, 0.01, 0.05)) });
    t.insert(format!("{p}layers.0.attn.wo_ud.weight"), T { dtype: "BF16", shape: vec![64, 64], data: bf16s(&wave(4096, 0.02, 0.05)) });
    t.insert(format!("{p}layers.0.attn_sconv.weight"), T { dtype: "BF16", shape: vec![8, 1, 4], data: bf16s(&wave(32, 0.5, 1.0)) });
    t.insert(format!("{p}layers.0.input_norm.weight"), T { dtype: "BF16", shape: vec![64], data: bf16s(&[1.0; 64]) });
    // NVFP4 experts on layer 0.
    let q: Vec<_> = (0..E).map(|e| codec::quantize_nvfp4_expert(&wave(M * N, 0.07 + e as f32 * 0.01, 0.2), 2688.0).unwrap()).collect();
    let w = "layers.0.mlp.experts.w13_weight";
    t.insert(format!("{p}{w}"), T { dtype: "U8", shape: vec![E as u64, M as u64, N as u64 / 2], data: q.iter().flat_map(|x| x.codes.clone()).collect() });
    t.insert(format!("{p}{w}_scale"), T { dtype: "F8_E4M3", shape: vec![E as u64, M as u64, N as u64 / 16], data: q.iter().flat_map(|x| x.scales.clone()).collect() });
    t.insert(format!("{p}{w}_amax"), T { dtype: "F32", shape: vec![E as u64], data: f32s(&q.iter().map(|x| x.amax).collect::<Vec<_>>()) });
    t.insert(format!("{p}{w}_outer_scale_denominator"), T { dtype: "F32", shape: vec![], data: f32s(&[2688.0]) });
    // MXFP8 experts on layer 1.
    let (c, s) = codec::quantize_mxfp8(&wave(E * M * N, 0.05, 0.3)).unwrap();
    t.insert(format!("{p}layers.1.mlp.experts.w2_weight"), T { dtype: "F8_E4M3", shape: vec![E as u64, M as u64, N as u64], data: c });
    t.insert(format!("{p}layers.1.mlp.experts.w2_weight_scale"), T { dtype: "U8", shape: vec![E as u64, M as u64, N as u64 / 32], data: s });
    t
}

fn author_pack(dir: &Path, reference: &BTreeMap<String, T>) {
    std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
    std::fs::write(dir.join("tokenizer/tokenizer.json"), b"{}").unwrap();
    for s in repack::SIDECARS {
        std::fs::write(dir.join(s), s.as_bytes()).unwrap();
    }
    let p = "model.llm.";
    let r = |n: &str| &reference[&format!("{p}{n}")].data;
    let deq = |n: &str| -> Vec<f32> { r(n).chunks(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect() };
    let w = "layers.0.mlp.experts.w13_weight";
    let amax: Vec<f32> = r(&format!("{w}_amax")).chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut taps = deq("layers.0.attn_sconv.weight");
    taps.chunks_mut(4).for_each(|c| c.reverse());
    let entries = vec![
        ("meta.global", 3, 0, vec![4], vec![1, 2, 3, 4]),
        ("embed.weight", 0, 0, vec![8, 32], r("embed.weight").clone()),
        ("unembed.weight", 33, 0x20, vec![1, 4, 64], vec![7u8; 8 * 26]),
        ("L0.wq", 32, 0x20, vec![1, 64, 64], codec::encode_q8g32(&deq("layers.0.attn.wq_du.weight")).unwrap()),
        ("L0.wo", 32, 0x20, vec![1, 64, 64], codec::encode_q8g32(&deq("layers.0.attn.wo_ud.weight")).unwrap()),
        ("L0.attn_taps", 1, 0, vec![8, 4], f32s(&taps)),
        ("L0.w13", 31, 0x10, vec![E as u64, M as u64, N as u64],
            codec::pack_nvfp4(r(w), r(&format!("{w}_scale")), &amax, 2688.0).unwrap()),
        ("L1.w2", 30, 0x20, vec![E as u64, M as u64, N as u64],
            codec::pack_mxfp8(r("layers.1.mlp.experts.w2_weight"), r("layers.1.mlp.experts.w2_weight_scale")).unwrap()),
    ];
    write_hgn(&dir.join(repack::MAIN_FILE), "inkling2-mini", &entries);
}

fn options(root: &Path, out: &str) -> repack::Options {
    repack::Options {
        author: root.join("author"),
        source: root.join("edit.safetensors"),
        reference: Some(root.join("stock.safetensors")),
        output: root.join(out),
        identity: "inkling2-mini".into(),
        all: false,
        layers: None,
        allow_unmapped: false,
        tolerance: 1e-3,
        threads: 2,
        dry_run: false,
        sha256: true,
    }
}

fn payload(path: &Path, name: &str) -> (Vec<u8>, u32) {
    let bytes = std::fs::read(path).unwrap();
    let t = hgn::read(path).unwrap();
    let e = t.get(name).unwrap();
    (bytes[e.offset as usize..(e.offset + e.size) as usize].to_vec(), e.checksum)
}

#[test]
fn repack_patches_only_edited_slots() {
    let root = tempfile::tempdir().unwrap();
    let root = root.path();
    let stock = reference();
    author_pack(&root.join("author"), &stock);
    write_st(&root.join("stock.safetensors"), &stock);

    let mut edit = reference();
    let p = "model.llm.";
    let wo = wave(4096, 0.021, 0.06);
    edit.get_mut(&format!("{p}layers.0.attn.wo_ud.weight")).unwrap().data = bf16s(&wo);
    let sconv = wave(32, 0.9, 1.0);
    edit.get_mut(&format!("{p}layers.0.attn_sconv.weight")).unwrap().data = bf16s(&sconv);
    // Code-only NVFP4 edit (as in Unbound): flip some nibbles.
    let w13 = edit.get_mut(&format!("{p}layers.0.mlp.experts.w13_weight")).unwrap();
    w13.data.iter_mut().step_by(5).for_each(|b| *b ^= 0x11);
    let w13_codes = w13.data.clone();
    // Dequantized BF16 release of the MXFP8 layer, with an edit.
    let w2 = wave(E * M * N, 0.051, 0.31);
    edit.insert(format!("{p}layers.1.mlp.experts.w2_weight"), T { dtype: "BF16", shape: vec![E as u64, M as u64, N as u64], data: bf16s(&w2) });
    edit.remove(&format!("{p}layers.1.mlp.experts.w2_weight_scale"));
    write_st(&root.join("edit.safetensors"), &edit);

    let report = repack::run(&options(root, "out")).unwrap();
    let mut slots: Vec<_> = report.patched.iter().map(|r| (r.slot.as_str(), r.method.as_str())).collect();
    slots.sort();
    assert_eq!(
        slots,
        [
            ("L0.attn_taps", "taps-reverse+f32"),
            ("L0.w13", "nvfp4-passthrough"),
            ("L0.wo", "q8g32"),
            ("L1.w2", "mxfp8-encode"),
        ]
    );
    assert_eq!(report.unchanged_slots, 3); // embed, unembed, wq

    let out = root.join("out").join(repack::MAIN_FILE);
    let author = root.join("author").join(repack::MAIN_FILE);
    assert_eq!(hgn::read(&out).unwrap().identity, "inkling2-mini");
    let deq = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| bf16::from_f32(*x).to_f32()).collect() };

    let (wo_out, x) = payload(&out, "L0.wo");
    assert_eq!(wo_out, codec::encode_q8g32(&deq(&wo)).unwrap());
    assert_eq!(x, hgn::xor32(&wo_out));

    let (taps_out, _) = payload(&out, "L0.attn_taps");
    let mut want = deq(&sconv);
    want.chunks_mut(4).for_each(|c| c.reverse());
    assert_eq!(taps_out, f32s(&want));

    let (w13_out, x) = payload(&out, "L0.w13");
    let r = &stock;
    let amax: Vec<f32> = r[&format!("{p}layers.0.mlp.experts.w13_weight_amax")].data.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let want = codec::pack_nvfp4(&w13_codes, &r[&format!("{p}layers.0.mlp.experts.w13_weight_scale")].data, &amax, 2688.0).unwrap();
    assert_eq!(w13_out, want);
    assert_eq!(x, hgn::xor32(&w13_out));

    let (w2_out, _) = payload(&out, "L1.w2");
    let (c, s) = codec::quantize_mxfp8(&deq(&w2)).unwrap();
    assert_eq!(w2_out, codec::pack_mxfp8(&c, &s).unwrap());

    for name in ["meta.global", "embed.weight", "unembed.weight", "L0.wq"] {
        assert_eq!(payload(&out, name), payload(&author, name), "{name} must stay the author's");
    }
    let (a, o) = (std::fs::read(&author).unwrap(), std::fs::read(&out).unwrap());
    assert_eq!(a.len(), o.len());
    for s in repack::SIDECARS {
        assert_eq!(std::fs::read(root.join("out").join(s)).unwrap(), s.as_bytes());
    }
    assert!(root.join("out/tokenizer/tokenizer.json").is_file());
    assert!(root.join("out/inkling-repack-manifest.json").is_file());
    assert_eq!(report.sha256.as_deref().map(str::len), Some(64));

    // A second run must not clobber the published output.
    assert!(repack::run(&options(root, "out")).is_err());
}

#[test]
fn repack_fails_closed_on_unsupported_edits() {
    let root = tempfile::tempdir().unwrap();
    let root = root.path();
    let stock = reference();
    author_pack(&root.join("author"), &stock);
    write_st(&root.join("stock.safetensors"), &stock);
    let p = "model.llm.";

    // Edited tensor with no HGN slot in this path.
    let mut edit = reference();
    edit.get_mut(&format!("{p}layers.0.input_norm.weight")).unwrap().data = bf16s(&[2.0; 64]);
    write_st(&root.join("edit.safetensors"), &edit);
    let err = repack::run(&options(root, "a")).unwrap_err().to_string();
    assert!(err.contains("no HGN slot"), "{err}");
    assert!(!root.join("a").exists());
    let mut o = options(root, "a");
    o.allow_unmapped = true;
    o.identity = "inkling2-mini-test".into();
    let report = repack::run(&o).unwrap();
    assert_eq!(report.unmapped, [format!("{p}layers.0.input_norm.weight")]);
    assert!(report.patched.is_empty());

    // Edited unembed: no Q6G32 encoder.
    let mut edit = reference();
    edit.get_mut(&format!("{p}unembed.weight")).unwrap().data = bf16s(&wave(256, 0.25, 0.1));
    write_st(&root.join("edit.safetensors"), &edit);
    let err = format!("{:#}", repack::run(&options(root, "b")).unwrap_err());
    assert!(err.contains("Q6G32"), "{err}");
    assert!(!root.join("b").exists());

    // Dry run writes nothing.
    let mut o = options(root, "c");
    o.dry_run = true;
    o.allow_unmapped = true;
    write_st(&root.join("edit.safetensors"), &reference());
    let report = repack::run(&o).unwrap();
    assert!(report.patched.is_empty() && report.dry_run);
    assert!(!root.join("c").exists());
}
