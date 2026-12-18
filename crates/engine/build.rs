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

fn compile(nvcc: &str, tmp: &Path, include: &Path, src: &Path, out: &Path) {
    let status = Command::new(nvcc)
        .env("TMPDIR", tmp)
        .args(["-O3", "-arch=sm_120a", "-cubin", "-I"])
        .arg(include)
        .arg("-o")
        .arg(out)
        .arg(src)
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn nvcc ({nvcc}): {e}"));
    assert!(status.success(), "nvcc failed for {}", src.display());
}

fn main() {
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    println!("cargo:rerun-if-changed=csrc");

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
    let nvcc = find_nvcc();

    let common_include = workspace_root.join("crates/kernels/csrc");
    let kernel_dir = common_include.clone();
    for name in [
        "norm_resid",
        "dense_int8",
        "moe_absvq",
        "gdp",
        "dsa",
        "sample",
    ] {
        let src = kernel_dir.join(format!("{name}.cu"));
        println!("cargo:rerun-if-changed={}", src.display());
        compile(
            &nvcc,
            &tmp_dir,
            &common_include,
            &src,
            &out_dir.join(format!("{name}.cubin")),
        );
    }
    println!(
        "cargo:rerun-if-changed={}",
        common_include.join("common.cuh").display()
    );

    let engine_src = manifest_dir.join("csrc/engine_ops.cu");
    compile(
        &nvcc,
        &tmp_dir,
        &common_include,
        &engine_src,
        &out_dir.join("engine_ops.cubin"),
    );
}
