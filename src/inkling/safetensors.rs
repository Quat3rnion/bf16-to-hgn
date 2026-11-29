//! Read-only safetensors access for Inkling checkpoints (single file, an
//! indexed shard directory, or a flat directory of shards). Quantized vendor
//! dtypes (U8, F8_E4M3) are exposed as raw bytes.

use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use memmap2::Mmap;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
    U8,
    F8E4m3,
    I64,
    Other,
}

impl Dtype {
    fn parse(s: &str) -> Self {
        match s {
            "BF16" => Self::Bf16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "U8" => Self::U8,
            "F8_E4M3" => Self::F8E4m3,
            "I64" => Self::I64,
            _ => Self::Other,
        }
    }
    pub fn is_float(self) -> bool {
        matches!(self, Self::Bf16 | Self::F16 | Self::F32)
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dtype: Dtype,
    pub dtype_name: String,
    pub shape: Vec<u64>,
    shard: usize,
    start: usize,
    end: usize,
}

impl Tensor {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }
}

pub struct Checkpoint {
    pub root: PathBuf,
    maps: Vec<Mmap>,
    pub tensors: BTreeMap<String, Tensor>,
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let shards: Vec<PathBuf> = if path.is_file() {
            vec![path.to_owned()]
        } else if path.is_dir() {
            let index = path.join("model.safetensors.index.json");
            if index.is_file() {
                let v: Value = serde_json::from_slice(&std::fs::read(&index)?)
                    .with_context(|| format!("parse {}", index.display()))?;
                let map = v["weight_map"].as_object().context("index has no weight_map")?;
                let mut names: Vec<String> = map
                    .values()
                    .map(|s| s.as_str().map(str::to_owned).context("non-string shard name"))
                    .collect::<Result<_>>()?;
                names.sort();
                names.dedup();
                for n in &names {
                    ensure!(
                        !n.contains('/') && !n.contains("..") && n.ends_with(".safetensors"),
                        "unsafe shard name {n:?}"
                    );
                }
                names.into_iter().map(|n| path.join(n)).collect()
            } else {
                let mut v: Vec<PathBuf> = std::fs::read_dir(path)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
                    .collect();
                v.sort();
                v
            }
        } else {
            bail!("checkpoint path not found: {}", path.display());
        };
        ensure!(!shards.is_empty(), "no .safetensors files in {}", path.display());
        let mut maps = Vec::new();
        let mut tensors = BTreeMap::new();
        for (si, shard) in shards.iter().enumerate() {
            let file = File::open(shard).with_context(|| format!("open {}", shard.display()))?;
            // SAFETY: read-only map; inputs must not be modified while the tool runs.
            let map = unsafe { Mmap::map(&file)? };
            parse_header(&map, si, &mut tensors)
                .with_context(|| format!("safetensors header {}", shard.display()))?;
            maps.push(map);
        }
        Ok(Self { root: path.to_owned(), maps, tensors })
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    pub fn bytes(&self, t: &Tensor) -> &[u8] {
        &self.maps[t.shard][t.start..t.end]
    }

    pub fn raw(&self, name: &str) -> Result<(&Tensor, &[u8])> {
        let t = self.get(name).with_context(|| format!("missing tensor {name}"))?;
        Ok((t, self.bytes(t)))
    }

    /// Decode a float tensor (or an element range of it) to f32.
    pub fn f32_range(&self, t: &Tensor, start: usize, len: usize) -> Result<Vec<f32>> {
        let b = self.bytes(t);
        let w = match t.dtype {
            Dtype::Bf16 | Dtype::F16 => 2,
            Dtype::F32 => 4,
            _ => bail!("tensor dtype {} is not a float type", t.dtype_name),
        };
        ensure!((start + len) * w <= b.len(), "tensor range out of bounds");
        let s = &b[start * w..(start + len) * w];
        Ok(match t.dtype {
            Dtype::Bf16 => s.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            Dtype::F16 => s.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            _ => s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        })
    }

    pub fn f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        self.f32_range(t, 0, t.numel() as usize)
    }
}

fn parse_header(map: &[u8], shard: usize, out: &mut BTreeMap<String, Tensor>) -> Result<()> {
    ensure!(map.len() >= 8, "truncated length prefix");
    let n = u64::from_le_bytes(map[..8].try_into()?) as usize;
    ensure!(n <= 100 << 20 && 8 + n <= map.len(), "invalid header length");
    let v: Value = serde_json::from_slice(&map[8..8 + n])?;
    let obj = v.as_object().context("header must be an object")?;
    let body = 8 + n;
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_name = meta["dtype"].as_str().context("missing dtype")?.to_owned();
        let shape: Vec<u64> = meta["shape"]
            .as_array()
            .context("missing shape")?
            .iter()
            .map(|d| d.as_u64().context("bad dimension"))
            .collect::<Result<_>>()?;
        let off = meta["data_offsets"].as_array().context("missing data_offsets")?;
        ensure!(off.len() == 2, "bad data_offsets");
        let s = off[0].as_u64().context("bad offset")? as usize;
        let e = off[1].as_u64().context("bad offset")? as usize;
        ensure!(s <= e && body + e <= map.len(), "{name}: data outside shard");
        ensure!(
            out.insert(
                name.clone(),
                Tensor {
                    dtype: Dtype::parse(&dtype_name),
                    dtype_name,
                    shape,
                    shard,
                    start: body + s,
                    end: body + e,
                }
            )
            .is_none(),
            "duplicate tensor {name}"
        );
    }
    Ok(())
}
