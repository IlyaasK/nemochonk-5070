//! Quick per-stage GPU profiler for Inkling-2-Mini (Native & LAMQ) to guide Hillclimb Round 2.
use nemochonk_inkling2::{Inkling2Runner, Inkling2RunnerConfig};
use nemochonk_runtime::ModelRunner;
use std::env;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let model_dir = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("/home/ilyaas/models/Inkling-2-Mini-LAMQ-8.9GB"),
    );
    let mut runner = Inkling2Runner::new(Inkling2RunnerConfig::from_dir(&model_dir, 8192, true))?;
    let prompt = runner.tokenizer().encode("What is 17 * 29? Explain step by step.");
    let _ = runner.prefill_logits(&prompt)?;
    // Warmup 3 decode tokens
    let mut tok = 220u32;
    for _ in 0..3 {
        let l = runner.prefill_logits(&[tok])?;
        tok = l
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
    }
    // Now run 10 profiled decode steps via profile_step
    let prof = runner.profile_decode_step(220, 10)?;
    println!("=== PROFILE {} ({:?}) ===", runner.model_id(), runner.weights_format());
    println!("{prof}");
    Ok(())
}
