//! Minimal HGN entry-table access for in-place slot patching.
//!
//! The Inkling author pack uses stores (3, 29..33) that the strict
//! Flash-Next container reader does not accept, so this reader only checks
//! the framing it needs: magic, entry table bounds and payload bounds.

use anyhow::{ensure, Context, Result};
use std::{
    collections::BTreeMap,
    fs::File,
    os::unix::fs::FileExt,
    path::Path,
};

pub const HEADER_SIZE: u64 = 104;
pub const ENTRY_SIZE: u64 = 160;
const MAGIC: &[u8; 4] = b"HGN1";

#[derive(Debug, Clone)]
pub struct RawEntry {
    pub index: usize,
    pub name: String,
    pub code: u32,
    pub variant: u32,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub size: u64,
    pub checksum: u32,
}

impl RawEntry {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }
}

#[derive(Debug)]
pub struct RawHgn {
    pub identity: String,
    pub file_size: u64,
    pub entries: Vec<RawEntry>,
    pub by_name: BTreeMap<String, usize>,
}

pub fn read(path: &Path) -> Result<RawHgn> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    read_file(&file).with_context(|| format!("parse HGN {}", path.display()))
}

pub fn read_file(file: &File) -> Result<RawHgn> {
    let file_size = file.metadata()?.len();
    ensure!(file_size >= HEADER_SIZE, "truncated HGN header");
    let mut header = [0u8; HEADER_SIZE as usize];
    file.read_exact_at(&mut header, 0)?;
    ensure!(&header[..4] == MAGIC, "invalid HGN magic");
    let count = u64::from_le_bytes(header[8..16].try_into()?);
    ensure!(count > 0 && count <= 1 << 20, "invalid HGN tensor count {count}");
    let table_len = count * ENTRY_SIZE;
    ensure!(HEADER_SIZE + table_len <= file_size, "HGN entry table exceeds file");
    let identity = text(&header[40..104]).context("identity")?;
    let mut table = vec![0u8; table_len as usize];
    file.read_exact_at(&mut table, HEADER_SIZE)?;
    let mut entries = Vec::with_capacity(count as usize);
    let mut by_name = BTreeMap::new();
    for (index, e) in table.chunks_exact(ENTRY_SIZE as usize).enumerate() {
        let name = text(&e[..96]).with_context(|| format!("entry {index} name"))?;
        let code = u32le(e, 96);
        let rank = u32le(e, 100) as usize;
        ensure!(rank <= 4, "{name}: invalid rank {rank}");
        let mut shape = Vec::with_capacity(rank);
        for i in 0..rank {
            let d = i64::from_le_bytes(e[104 + i * 8..112 + i * 8].try_into()?);
            ensure!(d > 0, "{name}: invalid dimension");
            shape.push(d as u64);
        }
        let offset = u64::from_le_bytes(e[136..144].try_into()?);
        let size = u64::from_le_bytes(e[144..152].try_into()?);
        ensure!(
            offset >= HEADER_SIZE + table_len
                && offset.checked_add(size).is_some_and(|end| end <= file_size),
            "{name}: payload outside file"
        );
        ensure!(by_name.insert(name.clone(), index).is_none(), "duplicate HGN tensor {name}");
        entries.push(RawEntry {
            index,
            name,
            code,
            variant: u32le(e, 156),
            shape,
            offset,
            size,
            checksum: u32le(e, 152),
        });
    }
    Ok(RawHgn { identity, file_size, entries, by_name })
}

impl RawHgn {
    pub fn get(&self, name: &str) -> Option<&RawEntry> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }
}

/// XOR of little-endian u32 words; a trailing partial word is zero-padded.
pub fn xor32(data: &[u8]) -> u32 {
    let mut x = 0u32;
    let mut words = data.chunks_exact(4);
    for w in &mut words {
        x ^= u32::from_le_bytes(w.try_into().expect("four bytes"));
    }
    let rest = words.remainder();
    if !rest.is_empty() {
        let mut p = [0u8; 4];
        p[..rest.len()].copy_from_slice(rest);
        x ^= u32::from_le_bytes(p);
    }
    x
}

/// Stream the stored payload and return its xor32.
pub fn payload_xor32(file: &File, entry: &RawEntry) -> Result<u32> {
    const CHUNK: u64 = 8 << 20;
    let mut buf = vec![0u8; CHUNK.min(entry.size) as usize];
    let mut x = 0u32;
    let mut done = 0u64;
    while done < entry.size {
        let take = (entry.size - done).min(CHUNK) as usize;
        file.read_exact_at(&mut buf[..take], entry.offset + done)?;
        // Chunks are multiples of 4, so word alignment is kept.
        x ^= xor32(&buf[..take]);
        done += take as u64;
    }
    Ok(x)
}

/// Overwrite one payload slot and its entry checksum.
pub fn patch_slot(file: &File, entry: &mut RawEntry, payload: &[u8]) -> Result<()> {
    ensure!(
        payload.len() as u64 == entry.size,
        "{}: encoded {} bytes, slot holds {}",
        entry.name,
        payload.len(),
        entry.size
    );
    file.write_all_at(payload, entry.offset)?;
    entry.checksum = xor32(payload);
    let at = HEADER_SIZE + entry.index as u64 * ENTRY_SIZE + 152;
    file.write_all_at(&entry.checksum.to_le_bytes(), at)?;
    Ok(())
}

/// Replace the NUL-padded identity at header bytes [40, 104).
pub fn set_identity(file: &File, identity: &str) -> Result<()> {
    ensure!(
        !identity.is_empty() && identity.len() <= 63 && identity.is_ascii() && !identity.contains('\0'),
        "identity must be 1..=63 ASCII bytes"
    );
    let mut field = [0u8; 64];
    field[..identity.len()].copy_from_slice(identity.as_bytes());
    file.write_all_at(&field, 40)?;
    Ok(())
}

fn text(bytes: &[u8]) -> Result<String> {
    let end = bytes.iter().position(|&b| b == 0).context("unterminated text field")?;
    ensure!(end > 0 && bytes[..end].is_ascii(), "invalid text field");
    Ok(std::str::from_utf8(&bytes[..end])?.to_owned())
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes"))
}

#[cfg(test)]
mod tests {
    use super::xor32;

    #[test]
    fn xor32_pads_tail() {
        assert_eq!(xor32(&[1, 0, 0, 0, 2, 0, 0, 0]), 3);
        assert_eq!(xor32(&[1, 0, 0, 0, 5]), 1 ^ 5);
    }
}
