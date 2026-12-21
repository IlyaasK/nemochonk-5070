//! Local, opt-in checkpoint store. Never deserialize lengths into allocations:
//! the current model and the exact matched input determine every transfer size.
use super::{state, History, Key, KvPrefix, Parked, StateImage, HIDDEN_BYTES};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

const MAGIC: &[u8; 8] = b"NCKV\x01\0\0\0";
const HEADER: usize = 8 + 32 + 1 + 8;
const CHECKSUM: usize = 32;

fn header(key: Key, f: usize) -> [u8; HEADER] {
    let mut buf = [0; HEADER];
    buf[..8].copy_from_slice(MAGIC);
    buf[8..40].copy_from_slice(&key.tag);
    buf[40] = key.mtp as u8;
    buf[41..].copy_from_slice(&(f as u64).to_le_bytes());
    buf
}

fn len(key: Key, f: usize) -> u64 {
    (HEADER
        + f * 4
        + state::state_bytes()
        + if key.mtp { HIDDEN_BYTES } else { 0 }
        + key.kv_bytes(f)
        + CHECKSUM) as u64
}

fn id(key: Key, tokens: &[u32]) -> String {
    let mut sha = Sha256::new();
    sha.update(&header(key, 0)[..41]);
    for token in tokens {
        sha.update(token.to_le_bytes());
    }
    format!("{:x}", sha.finalize())
}

fn open_read(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

struct Entry {
    key: Key,
    frontier: usize,
    size: u64,
    used: SystemTime,
}

pub(super) struct Disk {
    dir: PathBuf,
    entries: BTreeMap<String, Entry>,
    cap: u64,
}

impl Disk {
    pub(super) fn open(dir: &Path, gb: f64, ctx: usize) -> io::Result<Self> {
        if !gb.is_finite() || gb <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prefix-cache-disk-gb must be positive and finite",
            ));
        }
        fs::create_dir_all(dir)?;
        let mut disk = Self {
            dir: dir.into(),
            entries: BTreeMap::new(),
            cap: (gb * 1e9) as u64,
        };
        for item in fs::read_dir(dir)? {
            let item = item?;
            let name = item.file_name();
            let Some(name) = name.to_str().and_then(|s| s.strip_suffix(".nckv")) else {
                continue;
            };
            if name.len() != 64
                || !name.bytes().all(|b| b.is_ascii_hexdigit())
                || !item.file_type()?.is_file()
            {
                continue;
            }
            let path = item.path();
            let mut file = open_read(&path)?;
            let mut buf = [0; HEADER];
            if file.read_exact(&mut buf).is_err() || &buf[..8] != MAGIC || buf[40] > 1 {
                let _ = fs::remove_file(path);
                continue;
            }
            let key = Key {
                tag: buf[8..40].try_into().unwrap(),
                mtp: buf[40] != 0,
            };
            let f = u64::from_le_bytes(buf[41..].try_into().unwrap()) as usize;
            let meta = file.metadata()?;
            // Count larger contexts against the directory budget too. Only a
            // matching key can ever select one for this process's GPU.
            if f == 0 || f > u32::MAX as usize || meta.len() != len(key, f) {
                let _ = fs::remove_file(path);
                continue;
            }
            if f <= ctx {
                // Bind the header (including geometry) to the filename before
                // indexing it. Payload verification is deferred until a hit.
                let mut sha = Sha256::new();
                sha.update(&buf[..41]);
                io::copy(&mut file.take((f * 4) as u64), &mut sha)?;
                if format!("{:x}", sha.finalize()) != name {
                    let _ = fs::remove_file(path);
                    continue;
                }
            }
            disk.entries.insert(
                name.to_owned(),
                Entry {
                    key,
                    frontier: f,
                    size: meta.len(),
                    used: meta.modified()?,
                },
            );
        }
        disk.make_room(0)?;
        Ok(disk)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.nckv"))
    }

    fn make_room(&mut self, additional: u64) -> io::Result<()> {
        let mut used: u64 = self.entries.values().map(|e| e.size).sum();
        while used.saturating_add(additional) > self.cap {
            let Some((name, _)) = self.entries.iter().min_by_key(|(_, e)| e.used) else {
                break;
            };
            let name = name.clone();
            match fs::remove_file(self.path(&name)) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => used -= self.entries.remove(&name).unwrap().size,
            }
        }
        Ok(())
    }

    pub(super) fn contains(&self, key: Key, tokens: &[u32]) -> bool {
        self.entries.contains_key(&id(key, tokens))
    }

    pub(super) fn candidates(&self, key: Key, ids: &[u32], minimum: usize) -> Vec<(String, usize)> {
        let mut lengths: Vec<_> = self
            .entries
            .values()
            .filter(|e| e.key == key && minimum < e.frontier && e.frontier < ids.len())
            .map(|e| e.frontier)
            .collect();
        lengths.sort_unstable();
        lengths.dedup();
        // Hash the prompt once, cloning only the SHA state at candidate cuts.
        // Each address also binds its frontier via the exact token byte length.
        let mut sha = Sha256::new();
        sha.update(&header(key, 0)[..41]);
        let mut start = 0;
        let mut hits = Vec::new();
        for f in lengths {
            for token in &ids[start..f] {
                sha.update(token.to_le_bytes());
            }
            start = f;
            let name = format!("{:x}", sha.clone().finalize());
            if self.entries.contains_key(&name) {
                hits.push((name, f));
            }
        }
        hits.reverse();
        hits
    }

    pub(super) fn save(
        &mut self,
        key: Key,
        ids: &[u32],
        image: &StateImage,
        kv: &KvPrefix,
    ) -> io::Result<()> {
        let name = id(key, ids);
        let f = ids.len();
        let size = len(key, f);
        if size > self.cap || self.entries.contains_key(&name) {
            return Ok(());
        }
        self.make_room(size)?;
        let path = self.path(&name);
        let tmp = self.dir.join(format!(".{name}.{}.tmp", std::process::id()));
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp)?;
        let result = (|| -> io::Result<()> {
            let mut sha = Sha256::new();
            let mut emit = |bytes: &[u8]| -> io::Result<()> {
                sha.update(bytes);
                file.write_all(bytes)
            };
            emit(&header(key, f))?;
            let tokens: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            emit(&tokens)?;
            emit(&image.recurrent)?;
            if let Some(hidden) = &image.last_h_final {
                emit(hidden)?;
            }
            for (off, bytes, pad) in KvPrefix::planes(kv.frontier, f, key.mtp) {
                emit(&kv.data[off..off + bytes])?;
                // Do not persist the still-uncommitted token at this cut.
                emit(&[0; 132][..pad])?;
            }
            file.write_all(&sha.finalize())?;
            file.sync_all()?;
            fs::rename(&tmp, &path)?;
            File::open(&self.dir)?.sync_all()
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result?;
        self.entries.insert(
            name,
            Entry {
                key,
                frontier: f,
                size,
                used: SystemTime::now(),
            },
        );
        Ok(())
    }

    pub(super) fn load(&mut self, name: String, key: Key, ids: &[u32]) -> Option<Parked> {
        let path = self.path(&name);
        let f = ids.len();
        let read = || -> io::Result<Parked> {
            let mut file = open_read(&path)?;
            let invalid = || io::Error::from(io::ErrorKind::InvalidData);
            if file.metadata()?.len() != len(key, f) {
                return Err(invalid());
            }
            let mut sha = Sha256::new();
            let mut take = |data: &mut [u8]| -> io::Result<()> {
                file.read_exact(data)?;
                sha.update(&*data);
                Ok(())
            };
            let mut buf = [0; HEADER];
            take(&mut buf)?;
            if buf != header(key, f) {
                return Err(invalid());
            }
            let mut tokens = vec![0; f * 4];
            take(&mut tokens)?;
            if !tokens
                .chunks_exact(4)
                .zip(ids)
                .all(|(b, t)| b == t.to_le_bytes())
            {
                return Err(invalid());
            }
            drop(tokens);
            let mut recurrent = vec![0; state::state_bytes()];
            take(&mut recurrent)?;
            let mut last_h_final = key.mtp.then(|| vec![0; HIDDEN_BYTES]);
            if let Some(h) = &mut last_h_final {
                take(h)?;
            }
            let mut data = vec![0; key.kv_bytes(f)];
            take(&mut data)?;
            let mut checksum = [0; CHECKSUM];
            file.read_exact(&mut checksum)?;
            if checksum != <[u8; 32]>::from(sha.finalize()) {
                return Err(invalid());
            }
            let _ = file.set_modified(SystemTime::now());
            let image = Arc::new(StateImage {
                frontier: f,
                recurrent,
                last_h_final,
            });
            Ok(Parked {
                history: History {
                    key,
                    tokens: ids.to_vec(),
                    images: [image].into(),
                    ..History::default()
                },
                kv: KvPrefix { frontier: f, data },
            })
        };
        match read() {
            Ok(entry) => {
                self.entries.get_mut(&name)?.used = SystemTime::now();
                Some(entry)
            }
            Err(e) => {
                if matches!(
                    e.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                ) {
                    let _ = fs::remove_file(path);
                }
                self.entries.remove(&name);
                None
            }
        }
    }
}
