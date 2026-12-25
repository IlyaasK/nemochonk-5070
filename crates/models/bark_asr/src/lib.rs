//! Bare-metal `sm_120a` RTX 5070 ASR engine for:
//! - `LoyalAI/Underdog-Bark-3.0-Pro` (`1.25 GB` BF16 `ParakeetForTDT`, `4.29%` WER)
//! - `LoyalAI/Underdog-Bark-3.0-Plus` (`180 MB` `model.bark` lossless rANS/levels2, `4.76%` WER)

pub mod audio;
pub mod bark_format;
pub mod config;
pub mod kernels;
pub mod runner;
pub mod weights;

pub use audio::{
    build_slaney_mel_filters, load_wav, parse_wav_bytes, resample_linear, split_at_pauses,
    LogMelFeatures, MelFrontend, WavAudio, DEFAULT_LEADING_PAD_SAMPLES, HOP_LENGTH, N_FFT, N_MELS,
    SAMPLE_RATE, WIN_LENGTH,
};
pub use bark_format::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, BarkArchive, BarkEntry, BarkHeader, DecodedLevels2,
    DecodedTensor,
};
pub use config::{BarkAsrConfig, BarkEncoderConfig, BarkFormat, BarkNvfp4Mode, BarkPrecision, BarkVocab};
pub use kernels::BarkSm120Kernels;
pub use runner::{BarkAsrEngine, TranscriptResult, TranscriptToken};
pub use weights::{BarkLinear, BarkWeights};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scratch_dir() -> PathBuf {
        PathBuf::from(
            "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch",
        )
    }

    #[test]
    fn cpu_wav_and_log_mel_match_oracle_exact() {
        let wav_path = scratch_dir().join("bark_test_10s.wav");
        let mel_path = scratch_dir().join("bark_test_10s_mel.bin");
        if !wav_path.exists() || !mel_path.exists() {
            eprintln!("skipping (oracle fixtures missing)");
            return;
        }
        let wav = load_wav(&wav_path).expect("load_wav");
        assert_eq!(wav.sample_rate, 16_000);
        assert_eq!(wav.samples.len(), 160_000);

        let fe = MelFrontend::new();
        let got = fe.extract(&wav.samples, DEFAULT_LEADING_PAD_SAMPLES);
        assert_eq!(got.n_frames, 1026);
        assert_eq!(got.valid_frames, 1025);

        let raw = std::fs::read(&mel_path).expect("read mel oracle");
        assert_eq!(raw.len(), got.data.len() * 4);
        let mut max_abs = 0.0f32;
        for (i, ch) in raw.chunks_exact(4).enumerate() {
            let ref_v = f32::from_le_bytes(ch.try_into().unwrap());
            let d = (got.data[i] - ref_v).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
        eprintln!("log-mel max_abs vs Python/librosa oracle: {max_abs:.3e}");
        assert!(max_abs < 1e-5, "log-mel max_abs {max_abs} >= 1e-5");
    }

    #[test]
    fn cpu_safetensors_and_bark_headers_and_rans_bit_exact() {
        let pro_dir = PathBuf::from("/home/ilyaas/models/Underdog-Bark-3.0-Pro");
        let plus_dir = PathBuf::from("/home/ilyaas/models/Underdog-Bark-3.0-Plus");
        let ref_json = scratch_dir().join("bark_ref_outputs.json");
        if !pro_dir.exists() || !plus_dir.exists() || !ref_json.exists() {
            eprintln!("skipping (checkpoints or oracle json missing)");
            return;
        }

        // 1) Pro safetensors header & config
        let (fmt_pro, cfg_pro) = BarkAsrConfig::from_model_dir(&pro_dir).expect("pro cfg");
        assert_eq!(fmt_pro, BarkFormat::SafetensorsPro);
        assert_eq!(cfg_pro.encoder_config.num_hidden_layers, 24);
        assert_eq!(cfg_pro.encoder_config.hidden_size, 1024);
        assert_eq!(cfg_pro.encoder_config.intermediate_size, 4096);
        assert_eq!(cfg_pro.vocab_size, 8193);
        assert_eq!(cfg_pro.blank_token_id, 8192);
        assert_eq!(cfg_pro.encoder_len(1025), 129);
        let ckpt = nemochonk_model::safetensors::Checkpoint::open_file(pro_dir.join("model.safetensors"))
            .expect("open pro safetensors");
        assert_eq!(ckpt.tensor_count(), 723);
        let pro_vocab = BarkVocab::from_model_dir(&pro_dir, &cfg_pro).expect("pro vocab");
        assert_eq!(pro_vocab.pieces.len(), 8192);

        // 2) Plus model.bark header & vocab
        let (fmt_plus, cfg_plus) = BarkAsrConfig::from_model_dir(&plus_dir).expect("plus cfg");
        assert_eq!(fmt_plus, BarkFormat::BarkLevelsPlus);
        assert_eq!(cfg_plus.encoder_config.num_hidden_layers, 24);
        assert_eq!(cfg_plus.encoder_len(1025), 129);
        let plus_vocab = BarkVocab::from_model_dir(&plus_dir, &cfg_plus).expect("plus vocab");
        assert_eq!(plus_vocab.pieces.len(), 8192);
        assert_eq!(pro_vocab.pieces, plus_vocab.pieces);

        // 3) Bit-exact rANS + LZMA decode vs constriction==0.5.0 reference JSON!
        let ref_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&ref_json).unwrap()).unwrap();
        let samples = ref_val["rans_check"]["samples"].as_object().unwrap();
        let archive = BarkArchive::open(&plus_dir.join("model.bark")).expect("open model.bark");
        assert_eq!(archive.header.index.len(), 723);

        for tname in [
            "encoder.layers.0.self_attn.q_proj.weight",
            "encoder.layers.23.feed_forward1.linear1.weight",
        ] {
            let (idx, _) = archive.find(tname).unwrap();
            let DecodedTensor::Levels2(l2) = archive.decode_entry(idx).expect("decode levels2")
            else {
                panic!("expected levels2 for {tname}");
            };
            let s = &samples[tname];
            let r0: Vec<f64> = s["row0_first16"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            for (c, &exp) in r0.iter().enumerate() {
                let got = l2.get_f32(0, c);
                assert_eq!(
                    got.to_bits(),
                    (exp as f32).to_bits(),
                    "bit mismatch {tname} [0,{c}]: got={got} exp={exp}"
                );
            }
            let r1: Vec<f64> = s["row1_first8"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            for (c, &exp) in r1.iter().enumerate() {
                let got = l2.get_f32(1, c);
                assert_eq!(
                    got.to_bits(),
                    (exp as f32).to_bits(),
                    "bit mismatch {tname} [1,{c}]: got={got} exp={exp}"
                );
            }
        }

        for tname in [
            "encoder.subsampling.layers.3.weight",
            "decoder.decoder_projector.weight",
            "encoder.subsampling.linear.weight",
        ] {
            let (idx, _) = archive.find(tname).unwrap();
            let DecodedTensor::F32(v) = archive.decode_entry(idx).expect("decode ansint") else {
                panic!("expected f32 for {tname}");
            };
            let s = &samples[tname];
            let f16: Vec<f64> = s["flat_first16"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            for (i, &exp) in f16.iter().enumerate() {
                assert_eq!(
                    v[i].to_bits(),
                    (exp as f32).to_bits(),
                    "bit mismatch {tname} first[{i}]: got={} exp={exp}",
                    v[i]
                );
            }
            let l8: Vec<f64> = s["flat_last8"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            for (i, &exp) in l8.iter().enumerate() {
                let idx_v = v.len() - 8 + i;
                assert_eq!(
                    v[idx_v].to_bits(),
                    (exp as f32).to_bits(),
                    "bit mismatch {tname} last[{i}]: got={} exp={exp}",
                    v[idx_v]
                );
            }
        }

        // Verify oracle transcript decodes cleanly with our Rust vocab.
        let pro_ids: Vec<u32> = ref_val["pro"]["tdt"]["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            pro_vocab.decode_ids(&pro_ids),
            ref_val["pro"]["tdt"]["transcript"].as_str().unwrap()
        );
    }
}
