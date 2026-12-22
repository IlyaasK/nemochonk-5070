use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_shader(compiler: &str, is_glslc: bool, src: &Path, dst: &Path) {
    let mut cmd = Command::new(compiler);
    if is_glslc {
        cmd.args([
            "--target-env=vulkan1.4",
            "--target-spv=spv1.6",
            "-O",
            "-o",
        ])
        .arg(dst)
        .arg(src);
    } else {
        cmd.args([
            "-V",
            "--target-env",
            "vulkan1.4",
            "--target-spv",
            "spv1.6",
            "-o",
        ])
        .arg(dst)
        .arg(src);
    }
    let out = cmd.output().expect("failed to invoke shader compiler");
    if !out.status.success() {
        panic!(
            "Shader compilation failed for {}:\nSTDOUT:\n{}\nSTDERR:\n{}",
            src.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn find_compiler() -> (String, bool) {
    if Command::new("glslc").arg("--version").output().is_ok() {
        return ("glslc".to_string(), true);
    }
    if Command::new("glslangValidator")
        .arg("--version")
        .output()
        .is_ok()
    {
        return ("glslangValidator".to_string(), false);
    }
    panic!("Neither `glslc` nor `glslangValidator` found in PATH!");
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let spv_dir = out_dir.join("spv");
    fs::create_dir_all(&spv_dir).unwrap();

    println!("cargo:rerun-if-changed=shaders");

    let (compiler, is_glslc) = find_compiler();

    let mut entries: Vec<PathBuf> = fs::read_dir(&shader_dir)
        .expect("shaders/ directory missing")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("comp"))
        .collect();
    entries.sort();

    for src in &entries {
        println!("cargo:rerun-if-changed={}", src.display());
        let stem = src.file_stem().unwrap().to_str().unwrap();
        let dst = spv_dir.join(format!("{stem}.spv"));
        compile_shader(&compiler, is_glslc, src, &dst);
    }
}
