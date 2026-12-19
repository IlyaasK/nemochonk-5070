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
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let target_dir = env::var("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| workspace_root.join("target"));
    let tmp_dir = target_dir.join("tmp");
    fs::create_dir_all(&tmp_dir).expect("create target/tmp");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let src = manifest_dir.join("csrc/pdl_test.cu");
    println!("cargo:rerun-if-changed={}", src.display());
    let out = out_dir.join("pdl_test.cubin");
    let status = Command::new(find_nvcc())
        .env("TMPDIR", &tmp_dir)
        .args(["-O3", "-arch=sm_120a", "-cubin", "-o"])
        .arg(&out)
        .arg(&src)
        .status()
        .expect("failed to spawn nvcc for pdl_test.cu");
    assert!(status.success(), "nvcc failed for {}", src.display());
}
