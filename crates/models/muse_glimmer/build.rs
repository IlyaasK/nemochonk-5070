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

fn compile_cubin(nvcc: &str, tmp_dir: &Path, src: &Path, out: &Path) {
    let status = Command::new(nvcc)
        .env("TMPDIR", tmp_dir)
        .args(["-O3", "-arch=sm_120a", "-cubin", "-o"])
        .arg(out)
        .arg(src)
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn nvcc ({nvcc}): {e}"));
    assert!(
        status.success(),
        "nvcc failed for {} with {status}",
        src.display()
    );
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/muse_mfu_sm120.cu");
    println!("cargo:rerun-if-changed=csrc/puli_ternary_sm120.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let target_dir = env::var("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| workspace_root.join("target"));
    let tmp_dir = target_dir.join("tmp");
    fs::create_dir_all(&tmp_dir).expect("create target/tmp");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = find_nvcc();

    compile_cubin(
        &nvcc,
        &tmp_dir,
        &manifest_dir.join("csrc/muse_mfu_sm120.cu"),
        &out_dir.join("muse_mfu_sm120.cubin"),
    );
    compile_cubin(
        &nvcc,
        &tmp_dir,
        &manifest_dir.join("csrc/puli_ternary_sm120.cu"),
        &out_dir.join("puli_ternary_sm120.cubin"),
    );
}
