use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> String {
    if let Ok(v) = env::var("NVCC") {
        if !v.is_empty() {
            return v;
        }
    }
    for cand in ["/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"] {
        if Path::new(cand).exists() {
            return cand.to_string();
        }
    }
    "nvcc".to_string()
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/bark_sm120.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_dir = env::var("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.join("target"));
    let tmp_dir = target_dir.join("tmp");
    fs::create_dir_all(&tmp_dir).expect("create tmp dir");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = find_nvcc();
    let src = manifest_dir.join("csrc/bark_sm120.cu");
    let out = out_dir.join("bark_sm120.cubin");

    // Deliberately NO --use_fast_math for exact numerical parity.
    let status = Command::new(&nvcc)
        .env("TMPDIR", &tmp_dir)
        .args(["-O3", "-arch=sm_120a", "-cubin", "-o"])
        .arg(&out)
        .arg(&src)
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn nvcc ({nvcc}): {e}"));
    assert!(
        status.success(),
        "nvcc failed for {} with {status}",
        src.display()
    );
}
