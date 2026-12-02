//! Inkling-2-Mini HF edit -> HGN repack.
//!
//! Strategy (see the README section "Inkling-2-Mini repack"): copy the author preview pack
//! `inkling2-mini.hgn`, overwrite only the slots whose source tensors were
//! edited, refresh each patched entry's xor32 and keep the identity the
//! `inkling-preview` server requires. Vision/MTP sidecars and the tokenizer
//! are copied from the author pack unchanged.

use super::{
    codec::{self, CODE_BF16, CODE_F32, CODE_MXFP8, CODE_NVFP4, CODE_Q6G32, CODE_Q8G32},
    hgn::{self, RawEntry, RawHgn},
    safetensors::{Checkpoint, Dtype, Tensor},
};
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::Read,
    ops::RangeInclusive,
    path::{Path, PathBuf},
};

pub const MAIN_FILE: &str = "inkling2-mini.hgn";
pub const DEFAULT_IDENTITY: &str = "inkling2-mini";
pub const SIDECARS: [&str; 3] = [
    "inkling2-mini-vision.hgn",
    "inkling2-mini-mtp.hgn",
    "inkling2-mini-mtp-vmap.bin",
];
const HF_PREFIX: &str = "model.llm.";

#[derive(Debug, Clone)]
pub struct Options {
    /// Author pack directory or its main `.hgn` file.
    pub author: PathBuf,
    /// Edited HF checkpoint (file or directory).
    pub source: PathBuf,
    /// Unedited checkpoint to diff against. Without it, `all` must be set.
    pub reference: Option<PathBuf>,
    pub output: PathBuf,
    pub identity: String,
    /// Patch every mappable source tensor, not only changed ones.
    pub all: bool,
    pub layers: Option<RangeInclusive<usize>>,
    /// Report (and drop) changed source tensors that have no HGN slot instead of failing.
    pub allow_unmapped: bool,
    /// Relative RMSE above which a dtype-mismatched tensor counts as changed.
    pub tolerance: f64,
    pub threads: usize,
    pub dry_run: bool,
    pub sha256: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Same layout; codec chosen by the author slot code.
    Plain,
    /// HF `[C,1,4]` short-conv weight -> `[C,4]` with the taps reversed.
    Taps,
    /// HF dynamic `static_w` `[4,C]` -> `[C,4]` transpose.
    Stat,
    /// Expert stack: `*_weight` (+ vendor scale/amax/denominator).
    Expert,
}

#[derive(Debug, Clone, Serialize)]
pub struct Slot {
    pub hgn: String,
    pub kind: Kind,
    /// HF tensors feeding this slot; the main weight first.
    pub hf: Vec<String>,
}

/// Map one HF tensor name to its HGN slot.
pub fn classify(name: &str) -> Option<(String, Kind)> {
    let rest = name.strip_prefix(HF_PREFIX)?;
    match rest {
        "embed.weight" => return Some(("embed.weight".into(), Kind::Plain)),
        "unembed.weight" => return Some(("unembed.weight".into(), Kind::Plain)),
        _ => {}
    }
    let rest = rest.strip_prefix("layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let slot = |s: &str, k| Some((format!("L{layer}.{s}"), k));
    match tail {
        "attn.wq_du.weight" => slot("wq", Kind::Plain),
        "attn.wk_dv.weight" => slot("wk", Kind::Plain),
        "attn.wv_dv.weight" => slot("wv", Kind::Plain),
        "attn.wo_ud.weight" => slot("wo", Kind::Plain),
        "attn.gate_attn.weight" => slot("wgate", Kind::Plain),
        "attn.wr_du.weight" => slot("wr", Kind::Plain),
        "attn.attn_sink_proj.weight" => slot("wsink", Kind::Plain),
        "attn_sconv.weight" => slot("attn_taps", Kind::Taps),
        "attn.k_sconv.weight" => slot("k_taps", Kind::Taps),
        "attn.v_sconv.weight" => slot("v_taps", Kind::Taps),
        "mlp_sconv.weight" => slot("mlp_taps", Kind::Taps),
        "attn.k_sconv.static_w" | "attn.k_sconv.static_w.weight" => slot("k_stat", Kind::Stat),
        "attn.v_sconv.static_w" | "attn.v_sconv.static_w.weight" => slot("v_stat", Kind::Stat),
        "attn.k_sconv.weight_proj" | "attn.k_sconv.weight_proj.weight" => slot("k_wproj", Kind::Plain),
        "attn.v_sconv.weight_proj" | "attn.v_sconv.weight_proj.weight" => slot("v_wproj", Kind::Plain),
        "mlp.gate.weight" => slot("router.w", Kind::Plain),
        "mlp.gate.bias" => slot("router.b", Kind::Plain),
        _ => {
            if let Some(e) = tail.strip_prefix("mlp.experts.") {
                for w in ["w13", "w2"] {
                    if let Some(s) = e.strip_prefix(w).and_then(|s| s.strip_prefix("_weight")) {
                        if ["", "_scale", "_amax", "_outer_scale_denominator"].contains(&s) {
                            return slot(w, Kind::Expert);
                        }
                    }
                }
                return None;
            }
            let c = tail.strip_prefix("controllers.")?;
            let (who, part) = c.split_once('.')?;
            let gate = match who {
                "attn" => "gate_q",
                "k" => "gate_k",
                "v" => "gate_v",
                "mlp" => "gate_mlp",
                _ => return None,
            };
            let part = part.strip_suffix("_weight")?;
            ["down", "forget", "gain"]
                .contains(&part)
                .then(|| (format!("L{layer}.{gate}.{part}"), Kind::Plain))
        }
    }
}

fn slot_layer(name: &str) -> Option<usize> {
    name.strip_prefix('L')?.split_once('.')?.0.parse().ok()
}

#[derive(Debug, Serialize)]
pub struct PatchRecord {
    pub slot: String,
    pub kind: Kind,
    pub code: u32,
    pub method: String,
    pub bytes: u64,
    pub source: Vec<String>,
    pub reason: String,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub author: String,
    pub source: String,
    pub reference: Option<String>,
    pub output: String,
    pub identity: String,
    pub dry_run: bool,
    pub patched: Vec<PatchRecord>,
    pub unchanged_slots: usize,
    /// Slots left as the author tensor although selected.
    pub skipped: Vec<String>,
    /// Changed (or, with `--all`, present) source tensors with no HGN slot.
    pub unmapped: Vec<String>,
    pub sidecars: Vec<String>,
    pub sha256: Option<String>,
}

/// Plan, then (unless dry-run) write the output pack.
pub fn run(opts: &Options) -> Result<Report> {
    ensure!(opts.all || opts.reference.is_some(), "pass --reference to diff against, or --all to patch every mappable tensor");
    ensure!(opts.threads > 0, "--threads must be at least 1");
    let (author_dir, author_main) = if opts.author.is_dir() {
        (opts.author.clone(), opts.author.join(MAIN_FILE))
    } else {
        let dir = opts.author.parent().map(Path::to_owned).unwrap_or_else(|| ".".into());
        (dir, opts.author.clone())
    };
    let author = hgn::read(&author_main)?;
    ensure!(
        author.identity.starts_with("inkling2-mini") && author.get("L0.w13").is_some(),
        "{} is not an Inkling-2-Mini main pack (identity {:?})",
        author_main.display(),
        author.identity
    );
    let source = Checkpoint::open(&opts.source).context("open --source")?;
    let reference = opts
        .reference
        .as_deref()
        .map(Checkpoint::open)
        .transpose()
        .context("open --reference")?;

    // Group source tensors into slots.
    let mut slots: BTreeMap<String, Slot> = BTreeMap::new();
    let mut unmapped_names = Vec::new();
    for name in source.tensors.keys() {
        match classify(name) {
            Some((hgn_name, kind)) => {
                if let (Some(r), Some(l)) = (&opts.layers, slot_layer(&hgn_name)) {
                    if !r.contains(&l) {
                        continue;
                    }
                }
                let s = slots.entry(hgn_name.clone()).or_insert_with(|| Slot { hgn: hgn_name, kind, hf: Vec::new() });
                ensure!(
                    kind == Kind::Expert || s.hf.is_empty(),
                    "source tensors {} and {name} both map to HGN slot {}",
                    s.hf[0],
                    s.hgn
                );
                s.hf.push(name.clone());
            }
            None => unmapped_names.push(name.clone()),
        }
    }
    for s in slots.values_mut() {
        if s.kind == Kind::Expert {
            // Main weight first, then scale, amax, denominator.
            s.hf.sort_by_key(|n| (expert_component_rank(n), n.clone()));
        }
    }

    // Unmapped tensors only matter when edited.
    let mut unmapped = Vec::new();
    for name in unmapped_names {
        let changed = match &reference {
            None => true,
            Some(r) => tensor_changed(&source, r, &name, opts.tolerance)?,
        };
        if changed {
            unmapped.push(name);
        }
    }
    if !unmapped.is_empty() && reference.is_some() && !opts.allow_unmapped {
        bail!(
            "{} edited source tensors have no HGN slot in this repack path (first: {}); pass --allow-unmapped to drop them",
            unmapped.len(),
            unmapped[0]
        );
    }

    // Decide which slots to patch and validate them before writing anything.
    let mut plan = Vec::new();
    let mut unchanged_slots = 0usize;
    let mut skipped = Vec::new();
    for slot in slots.values() {
        let entry = author
            .get(&slot.hgn)
            .with_context(|| format!("author pack has no slot {} (from {})", slot.hgn, slot.hf[0]))?;
        let diff = match &reference {
            Some(r) => slot_change(&source, r, slot, opts)?,
            None => None,
        };
        let reason = match diff {
            Some(why) => why,
            None if opts.all && entry.code == CODE_Q6G32 => {
                // No Q6G32 encoder: keep the author tensor and say so.
                skipped.push(format!("{}: no Q6G32 encoder; author tensor kept", slot.hgn));
                continue;
            }
            None if opts.all => "all".to_owned(),
            None => {
                unchanged_slots += 1;
                continue;
            }
        };
        let method = validate(&source, slot, entry)?;
        plan.push((slot.clone(), entry.clone(), method, reason));
    }

    let output_main = opts.output.join(MAIN_FILE);
    let mut report = Report {
        author: author_main.display().to_string(),
        source: opts.source.display().to_string(),
        reference: opts.reference.as_ref().map(|p| p.display().to_string()),
        output: output_main.display().to_string(),
        identity: opts.identity.clone(),
        dry_run: opts.dry_run,
        patched: plan
            .iter()
            .map(|(s, e, m, why)| PatchRecord {
                slot: s.hgn.clone(),
                kind: s.kind,
                code: e.code,
                method: m.clone(),
                bytes: e.size,
                source: s.hf.clone(),
                reason: why.clone(),
            })
            .collect(),
        unchanged_slots,
        skipped,
        unmapped,
        sidecars: Vec::new(),
        sha256: None,
    };
    if opts.dry_run {
        return Ok(report);
    }
    ensure!(!plan.is_empty() || opts.identity != author.identity, "nothing to patch: source matches the reference");

    std::fs::create_dir_all(&opts.output)?;
    ensure!(!output_main.exists(), "{} already exists", output_main.display());
    let partial = opts.output.join(format!(".{MAIN_FILE}.partial"));
    ensure!(!partial.exists(), "stale {} exists; remove it first", partial.display());
    copy_new(&author_main, &partial)?;
    let file = OpenOptions::new().read(true).write(true).open(&partial)?;
    let mut table: RawHgn = hgn::read_file(&file)?;
    for (slot, _, _, _) in &plan {
        let idx = table.by_name[&slot.hgn];
        let entry = &mut table.entries[idx];
        let payload = encode(&source, slot, entry, opts.threads)
            .with_context(|| format!("encode {}", slot.hgn))?;
        hgn::patch_slot(&file, entry, &payload)?;
        eprintln!("patched {} ({} bytes)", slot.hgn, entry.size);
    }
    hgn::set_identity(&file, &opts.identity)?;
    file.sync_all()?;
    // Read back every patched slot.
    let check = hgn::read_file(&file)?;
    ensure!(check.identity == opts.identity, "identity readback mismatch");
    for (slot, _, _, _) in &plan {
        let e = check.get(&slot.hgn).expect("slot exists");
        ensure!(hgn::payload_xor32(&file, e)? == e.checksum, "{}: xor32 readback mismatch", e.name);
    }
    if opts.sha256 {
        report.sha256 = Some(sha256_file(&partial)?);
    }
    drop(file);
    std::fs::rename(&partial, &output_main)?;
    report.sidecars = copy_sidecars(&author_dir, &opts.output)?;
    std::fs::write(
        opts.output.join("inkling-repack-manifest.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(report)
}

fn expert_component_rank(name: &str) -> u8 {
    if name.ends_with("_weight") {
        0
    } else if name.ends_with("_scale") {
        1
    } else if name.ends_with("_amax") {
        2
    } else {
        3
    }
}

fn component<'a>(c: &'a Checkpoint, slot: &Slot, suffix: &str) -> Option<&'a Tensor> {
    let base = slot.hf.iter().find(|n| n.ends_with("_weight"))?;
    c.get(&format!("{base}{suffix}"))
}

// --- change detection -----------------------------------------------------

fn same_bytes(a: &Checkpoint, ta: &Tensor, b: &Checkpoint, tb: &Tensor) -> bool {
    ta.dtype_name == tb.dtype_name && ta.shape == tb.shape && a.bytes(ta) == b.bytes(tb)
}

/// Relative RMSE accumulator.
#[derive(Default, Clone, Copy)]
struct Err2 {
    num: f64,
    den: f64,
}
impl Err2 {
    fn add(&mut self, a: &[f32], b: &[f32]) {
        for (&x, &y) in a.iter().zip(b) {
            let d = x as f64 - y as f64;
            self.num += d * d;
            self.den += y as f64 * y as f64;
        }
    }
    fn merge(self, o: Self) -> Self {
        Self { num: self.num + o.num, den: self.den + o.den }
    }
    fn rel(self) -> f64 {
        if self.den == 0.0 {
            if self.num == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            (self.num / self.den).sqrt()
        }
    }
}

fn tensor_changed(src: &Checkpoint, reference: &Checkpoint, name: &str, tol: f64) -> Result<bool> {
    let s = src.get(name).expect("source tensor");
    let Some(r) = reference.get(name) else { return Ok(true) };
    if same_bytes(src, s, reference, r) {
        return Ok(false);
    }
    if s.dtype.is_float() && r.dtype.is_float() && s.numel() == r.numel() {
        let mut e = Err2::default();
        e.add(&src.f32(s)?, &reference.f32(r)?);
        return Ok(e.rel() > tol);
    }
    Ok(true)
}

/// `Some(reason)` when the slot's source differs from the reference.
fn slot_change(src: &Checkpoint, reference: &Checkpoint, slot: &Slot, opts: &Options) -> Result<Option<String>> {
    if slot.kind != Kind::Expert {
        let name = &slot.hf[0];
        return Ok(tensor_changed(src, reference, name, opts.tolerance)?.then(|| "differs from reference".to_owned()));
    }
    // Expert: byte-equal on every component, else numeric compare per expert.
    let all_equal = slot.hf.iter().all(|n| {
        reference.get(n).is_some_and(|r| same_bytes(src, src.get(n).unwrap(), reference, r))
    });
    if all_equal {
        return Ok(None);
    }
    let s = ExpertView::new(src, slot)?;
    let Ok(r) = ExpertView::new(reference, slot) else {
        return Ok(Some("reference has no comparable expert tensors".into()));
    };
    if s.shape != r.shape {
        return Ok(Some("expert shape differs from reference".into()));
    }
    let err = par_map(s.shape[0] as usize, opts.threads, |e| {
        let mut acc = Err2::default();
        acc.add(&s.expert_f32(e)?, &r.expert_f32(e)?);
        Ok(acc)
    })?
    .into_iter()
    .fold(Err2::default(), Err2::merge);
    let rel = err.rel();
    Ok((rel > opts.tolerance).then(|| format!("relative rmse {rel:.3e} vs reference")))
}

/// Logical `[E, M, N]` view of an expert stack in any supported source form.
struct ExpertView<'a> {
    c: &'a Checkpoint,
    weight: &'a Tensor,
    form: Form<'a>,
    shape: [u64; 3],
}
enum Form<'a> {
    Float,
    Nvfp4 { scale: &'a Tensor, amax: Vec<f32>, denom: f32 },
    Mxfp8 { scale: &'a Tensor },
}

impl<'a> ExpertView<'a> {
    fn new(c: &'a Checkpoint, slot: &Slot) -> Result<Self> {
        let base = slot.hf.iter().find(|n| n.ends_with("_weight")).context("expert slot without *_weight")?;
        let weight = c.get(base).with_context(|| format!("missing {base}"))?;
        ensure!(weight.shape.len() == 3, "{base}: expected rank-3 expert stack");
        let [e, m, n] = [weight.shape[0], weight.shape[1], weight.shape[2]];
        let (form, shape) = match weight.dtype {
            d if d.is_float() => (Form::Float, [e, m, n]),
            Dtype::U8 => {
                let scale = component(c, slot, "_scale").with_context(|| format!("{base}: NVFP4 without _scale"))?;
                let amax_t = component(c, slot, "_amax").with_context(|| format!("{base}: NVFP4 without _amax"))?;
                let denom = match component(c, slot, "_outer_scale_denominator") {
                    Some(t) => {
                        let v = c.f32(t)?;
                        ensure!(v.len() == 1, "{base}: denominator must be a scalar");
                        v[0]
                    }
                    None => codec::NVFP4_DENOM,
                };
                let amax = c.f32(amax_t)?;
                ensure!(amax.len() as u64 == e, "{base}: amax needs one value per expert");
                ensure!(scale.numel() == e * m * n * 2 / 16, "{base}: NVFP4 scale shape");
                ensure!(matches!(scale.dtype, Dtype::F8E4m3 | Dtype::U8), "{base}: NVFP4 scale dtype");
                (Form::Nvfp4 { scale, amax, denom }, [e, m, n * 2])
            }
            Dtype::F8E4m3 => {
                let scale = component(c, slot, "_scale").with_context(|| format!("{base}: MXFP8 without _scale"))?;
                ensure!(scale.numel() * 32 == e * m * n, "{base}: MXFP8 scale shape");
                (Form::Mxfp8 { scale }, [e, m, n])
            }
            _ => bail!("{base}: unsupported expert dtype {}", weight.dtype_name),
        };
        Ok(Self { c, weight, form, shape })
    }

    fn per_expert(&self) -> usize {
        (self.shape[1] * self.shape[2]) as usize
    }

    fn expert_f32(&self, e: usize) -> Result<Vec<f32>> {
        let n = self.per_expert();
        match &self.form {
            Form::Float => self.c.f32_range(self.weight, e * n, n),
            Form::Nvfp4 { scale, amax, denom } => {
                let codes = &self.c.bytes(self.weight)[e * n / 2..(e + 1) * n / 2];
                let scales = &self.c.bytes(scale)[e * n / 16..(e + 1) * n / 16];
                codec::dequant_nvfp4_expert(codes, scales, amax[e], *denom)
            }
            Form::Mxfp8 { scale } => {
                let codes = &self.c.bytes(self.weight)[e * n..(e + 1) * n];
                let scales = &self.c.bytes(scale)[e * n / 32..(e + 1) * n / 32];
                codec::dequant_mxfp8(codes, scales)
            }
        }
    }
}

// --- encoding ---------------------------------------------------------------

/// Check that the slot can be encoded; returns the method name.
fn validate(src: &Checkpoint, slot: &Slot, entry: &RawEntry) -> Result<String> {
    let name = &slot.hf[0];
    let t = src.get(name).expect("source tensor");
    if slot.kind == Kind::Expert {
        let v = ExpertView::new(src, slot)?;
        ensure!(
            entry.shape == v.shape,
            "{}: author shape {:?} != source logical shape {:?}",
            entry.name,
            entry.shape,
            v.shape
        );
        return Ok(match (entry.code, &v.form) {
            (CODE_NVFP4, Form::Nvfp4 { .. }) => "nvfp4-passthrough",
            (CODE_NVFP4, Form::Float) => "nvfp4-encode",
            (CODE_MXFP8, Form::Mxfp8 { .. }) => "mxfp8-passthrough",
            (CODE_MXFP8, Form::Float) => "mxfp8-encode",
            (code, _) => bail!(
                "{}: source expert form {} cannot fill HGN store {code}",
                entry.name,
                t.dtype_name
            ),
        }
        .to_owned());
    }
    ensure!(t.dtype.is_float(), "{name}: dtype {} is not a float type", t.dtype_name);
    ensure!(
        t.numel() == entry.numel(),
        "{}: author shape {:?} has {} values, source {name} {:?} has {}",
        entry.name,
        entry.shape,
        entry.numel(),
        t.shape,
        t.numel()
    );
    match slot.kind {
        Kind::Taps => {
            let c = *t.shape.last().unwrap();
            ensure!(c == 4 && t.numel() % 4 == 0, "{name}: short-conv taps must end in 4");
        }
        Kind::Stat => ensure!(t.shape.len() == 2 && t.shape[0] == 4, "{name}: static_w must be [4, C]"),
        _ => {}
    }
    let method = match entry.code {
        CODE_BF16 if slot.kind == Kind::Plain && t.dtype == Dtype::Bf16 => "bf16-copy",
        CODE_BF16 => "bf16-rne",
        CODE_F32 => "f32",
        CODE_Q8G32 => {
            ensure!(t.numel() % 32 == 0, "{name}: Q8G32 needs a multiple of 32 values");
            "q8g32"
        }
        CODE_Q6G32 => bail!(
            "{}: source {name} is edited but there is no Q6G32 encoder; keep the author tensor (exclude it with --layers or revert the edit)",
            entry.name
        ),
        code => bail!("{}: HGN store {code} is not supported for {name}", entry.name),
    };
    let prefix = match slot.kind {
        Kind::Taps => "taps-reverse+",
        Kind::Stat => "transpose+",
        _ => "",
    };
    Ok(format!("{prefix}{method}"))
}

fn encode(src: &Checkpoint, slot: &Slot, entry: &RawEntry, threads: usize) -> Result<Vec<u8>> {
    if slot.kind == Kind::Expert {
        return encode_expert(src, slot, entry, threads);
    }
    let t = src.get(&slot.hf[0]).expect("source tensor");
    if entry.code == CODE_BF16 && slot.kind == Kind::Plain && t.dtype == Dtype::Bf16 {
        return Ok(src.bytes(t).to_vec());
    }
    let mut v = src.f32(t)?;
    match slot.kind {
        Kind::Taps => v.chunks_exact_mut(4).for_each(|row| row.reverse()),
        Kind::Stat => {
            let c = t.shape[1] as usize;
            let mut out = vec![0f32; v.len()];
            for k in 0..4 {
                for ch in 0..c {
                    out[ch * 4 + k] = v[k * c + ch];
                }
            }
            v = out;
        }
        _ => {}
    }
    match entry.code {
        CODE_BF16 => Ok(codec::f32_to_bf16_bytes(&v)),
        CODE_F32 => Ok(codec::f32_bytes(&v)),
        CODE_Q8G32 => {
            // Groups are independent; split on group boundaries.
            let chunk = (v.len() / 32).div_ceil(threads) * 32;
            let parts = par_map(v.len().div_ceil(chunk), threads, |i| {
                codec::encode_q8g32(&v[i * chunk..((i + 1) * chunk).min(v.len())])
            })?;
            let codes: usize = v.len();
            let mut out = Vec::with_capacity(codes + codes / 16);
            for p in &parts {
                out.extend_from_slice(&p[..p.len() / 34 * 32]);
            }
            for p in &parts {
                out.extend_from_slice(&p[p.len() / 34 * 32..]);
            }
            Ok(out)
        }
        code => bail!("unsupported HGN store {code}"),
    }
}

fn encode_expert(src: &Checkpoint, slot: &Slot, entry: &RawEntry, threads: usize) -> Result<Vec<u8>> {
    let v = ExpertView::new(src, slot)?;
    let experts = v.shape[0] as usize;
    match (entry.code, &v.form) {
        (CODE_NVFP4, Form::Nvfp4 { scale, amax, denom }) => {
            codec::pack_nvfp4(src.bytes(v.weight), src.bytes(scale), amax, *denom)
        }
        (CODE_MXFP8, Form::Mxfp8 { scale }) => codec::pack_mxfp8(src.bytes(v.weight), src.bytes(scale)),
        (CODE_NVFP4, Form::Float) => {
            let parts = par_map(experts, threads, |e| {
                codec::quantize_nvfp4_expert(&v.expert_f32(e)?, codec::NVFP4_DENOM)
            })?;
            let codes: Vec<u8> = parts.iter().flat_map(|p| p.codes.iter().copied()).collect();
            let scales: Vec<u8> = parts.iter().flat_map(|p| p.scales.iter().copied()).collect();
            let amax: Vec<f32> = parts.iter().map(|p| p.amax).collect();
            codec::pack_nvfp4(&codes, &scales, &amax, codec::NVFP4_DENOM)
        }
        (CODE_MXFP8, Form::Float) => {
            let parts = par_map(experts, threads, |e| codec::quantize_mxfp8(&v.expert_f32(e)?))?;
            let mut out = Vec::with_capacity(entry.size as usize);
            parts.iter().for_each(|(c, _)| out.extend_from_slice(c));
            parts.iter().for_each(|(_, s)| out.extend_from_slice(s));
            Ok(out)
        }
        _ => bail!("{}: unsupported expert form for store {}", entry.name, entry.code),
    }
}

/// Run `f(0..n)` on up to `threads` scoped workers, keeping index order.
fn par_map<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    let workers = threads.clamp(1, n.max(1));
    if workers == 1 {
        return (0..n).map(&f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<Option<Result<T>>> = (0..n).map(|_| None).collect();
    let slots = std::sync::Mutex::new(&mut results);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let r = f(i);
                slots.lock().unwrap()[i] = Some(r);
            });
        }
    });
    results.into_iter().map(|r| r.expect("every index ran")).collect()
}

// --- files ------------------------------------------------------------------

fn copy_new(from: &Path, to: &Path) -> Result<()> {
    let mut src = File::open(from)?;
    let mut dst = OpenOptions::new().write(true).create_new(true).open(to)?;
    std::io::copy(&mut src, &mut dst).with_context(|| format!("copy {} -> {}", from.display(), to.display()))?;
    dst.sync_all()?;
    Ok(())
}

fn copy_sidecars(author_dir: &Path, out: &Path) -> Result<Vec<String>> {
    let mut done = Vec::new();
    for name in SIDECARS {
        let (s, d) = (author_dir.join(name), out.join(name));
        if !s.is_file() {
            eprintln!("warning: author pack has no {name}; not copied");
            continue;
        }
        ensure!(!d.exists(), "{} already exists", d.display());
        if std::fs::hard_link(&s, &d).is_err() {
            copy_new(&s, &d)?;
        }
        done.push(name.to_owned());
    }
    let tok = author_dir.join("tokenizer");
    if tok.is_dir() {
        let dst = out.join("tokenizer");
        ensure!(!dst.exists(), "{} already exists", dst.display());
        copy_tree(&tok, &dst)?;
        done.push("tokenizer/".into());
    }
    Ok(done)
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let ft = e.file_type()?;
        let d = to.join(e.file_name());
        if ft.is_dir() {
            copy_tree(&e.path(), &d)?;
        } else if ft.is_file() {
            copy_new(&e.path(), &d)?;
        } else {
            bail!("refusing to copy non-regular file {}", e.path().display());
        }
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_covers_the_kit_name_map() {
        let c = |n: &str| classify(n).map(|(s, k)| (s, k));
        assert_eq!(c("model.llm.embed.weight"), Some(("embed.weight".into(), Kind::Plain)));
        assert_eq!(c("model.llm.layers.9.attn.wo_ud.weight"), Some(("L9.wo".into(), Kind::Plain)));
        assert_eq!(
            c("model.llm.layers.10.attn.attn_sink_proj.weight"),
            Some(("L10.wsink".into(), Kind::Plain))
        );
        assert_eq!(c("model.llm.layers.0.attn.gate_attn.weight"), Some(("L0.wgate".into(), Kind::Plain)));
        assert_eq!(c("model.llm.layers.3.attn_sconv.weight"), Some(("L3.attn_taps".into(), Kind::Taps)));
        assert_eq!(c("model.llm.layers.5.attn.k_sconv.static_w"), Some(("L5.k_stat".into(), Kind::Stat)));
        assert_eq!(c("model.llm.layers.5.attn.v_sconv.weight_proj.weight"), Some(("L5.v_wproj".into(), Kind::Plain)));
        assert_eq!(
            c("model.llm.layers.2.mlp.experts.w13_weight_outer_scale_denominator"),
            Some(("L2.w13".into(), Kind::Expert))
        );
        assert_eq!(c("model.llm.layers.2.mlp.experts.w2_weight"), Some(("L2.w2".into(), Kind::Expert)));
        assert_eq!(c("model.llm.layers.7.mlp.gate.bias"), Some(("L7.router.b".into(), Kind::Plain)));
        assert_eq!(c("model.llm.layers.7.controllers.k.forget_weight"), Some(("L7.gate_k.forget".into(), Kind::Plain)));
        assert_eq!(c("model.llm.layers.7.input_norm.weight"), None);
        assert_eq!(c("mtp.layers.0.weight"), None);
    }
}
