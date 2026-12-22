use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const KERNEL_SOURCES: &[&str] = &[
    "norm_resid",
    "dense_int8",
    "moe_absvq",
    "gdp",
    "dsa",
    "sample",
    "engine_ops",
    "attn_sm120",
    "recurrent_sm120",
    "nvfp4_sm120",
];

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
    let nvcc = find_nvcc();
    let csrc_dir = manifest_dir.join("csrc");

    println!(
        "cargo:rerun-if-changed={}",
        csrc_dir.join("common.cuh").display()
    );
    for name in KERNEL_SOURCES {
        println!(
            "cargo:rerun-if-changed={}",
            csrc_dir.join(format!("{name}.cu")).display()
        );
    }

    // Compile all seven Blackwell sm_120a cubins once, in parallel.
    std::thread::scope(|s| {
        let handles: Vec<_> = KERNEL_SOURCES
            .iter()
            .map(|&name| {
                let nvcc = &nvcc;
                let tmp_dir = &tmp_dir;
                let csrc_dir = &csrc_dir;
                let out_dir = &out_dir;
                s.spawn(move || {
                    let src = csrc_dir.join(format!("{name}.cu"));
                    let out = out_dir.join(format!("{name}.cubin"));
                    let status = Command::new(nvcc)
                        .env("TMPDIR", tmp_dir)
                        .args(["-O3", "-arch=sm_120a", "-cubin", "-I"])
                        .arg(csrc_dir)
                        .arg("-o")
                        .arg(&out)
                        .arg(&src)
                        .status()
                        .unwrap_or_else(|e| panic!("failed to spawn nvcc ({nvcc}): {e}"));
                    assert!(
                        status.success(),
                        "nvcc failed for {} with {status}",
                        src.display()
                    );
                })
            })
            .collect();
        for h in handles {
            h.join().expect("nvcc worker thread panicked");
        }
    });
}
