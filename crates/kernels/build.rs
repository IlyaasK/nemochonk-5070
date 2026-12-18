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
        .expect("workspace root (crates/kernels -> ../..)")
        .to_path_buf();
    let target_dir = env::var("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| workspace_root.join("target"));
    let tmp_dir = target_dir.join("tmp");
    fs::create_dir_all(&tmp_dir).expect("create target/tmp");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = find_nvcc();
    let csrc_dir = manifest_dir.join("csrc");
    let mut sources: Vec<PathBuf> = fs::read_dir(&csrc_dir)
        .expect("read csrc")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cu"))
        .collect();
    sources.sort();
    assert!(!sources.is_empty(), "no .cu sources in {}", csrc_dir.display());

    for src in sources {
        println!("cargo:rerun-if-changed={}", src.display());
        let stem = src.file_stem().unwrap().to_str().unwrap();
        let out = out_dir.join(format!("{stem}.cubin"));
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
}
