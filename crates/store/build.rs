use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/uring_shim.c");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let src = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"))
        .join("csrc/uring_shim.c");
    let obj = out_dir.join("uring_shim.o");
    let lib = out_dir.join("libnchk_uring_shim.a");
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let status = Command::new(&cc)
        .args(["-O2", "-fPIC", "-Wall", "-Wextra", "-c", "-o"])
        .arg(&obj)
        .arg(&src)
        .status()
        .expect("spawn cc");
    assert!(status.success(), "failed to compile {}", src.display());
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("spawn ar");
    assert!(status.success(), "failed to archive {}", lib.display());
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=nchk_uring_shim");
    println!("cargo:rustc-link-lib=uring");
}
