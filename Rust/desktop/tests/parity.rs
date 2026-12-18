use anyhow::{ensure, Context, Result};
use speech_api::{Backend, Output, RATE};
use speech_desktop::directory;
use speech_openvino::OpenVino;
use std::{fs, path::Path, sync::atomic::AtomicBool};

/// Requires the local reference recording, installed model packs and OpenVINO runtime.
#[test]
#[ignore]
fn middle_wav() -> Result<()> {
    let backend = OpenVino {
        directory: directory(),
        device: std::env::var("SPEECH_TEST_DEVICE").unwrap_or("GPU".into()),
    };
    compare_middle(&backend)
}

#[test]
#[ignore = "requires OpenVINO Runtime and the local RNN-T package and recording"]
fn openvino_prepared_session_reuses_graphs_between_jobs() -> Result<()> {
    use speech_workflow::{run, Job, PreparedSession, Source};

    let device = "CPU";
    let backend = OpenVino {
        directory: directory(),
        device: device.into(),
    };
    let model = backend
        .models()?
        .into_iter()
        .find(|m| m.id == "rnnt")
        .context("missing rnnt")?;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/middle.wav");
    let output = tempfile::tempdir()?;
    let stop = AtomicBool::new(false);
    for (streaming, context) in [(false, 0), (true, 160)] {
        let job = || Job {
            source: Source::File(fixture.clone()),
            model: model.clone(),
            context,
            streaming,
            output: output.path().join("prepared.json"),
        };
        let expected = run(&backend, device, job(), &stop, |_, _| {})?;
        assert!(expected["raw"]
            .as_str()
            .is_some_and(|text| !text.is_empty()));
        let mut prepared = PreparedSession::load(&backend, device, &model, context, streaming)?;
        for _ in 0..2 {
            let actual = prepared.run(job(), &stop, |_, _| {}, |_| {})?;
            for key in ["raw", "e2e", "seconds"] {
                assert_eq!(actual[key], expected[key], "{key}, streaming={streaming}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn vulkan_middle_wav() -> Result<()> {
    let backend = speech_vulkan::Vulkan {
        directory: speech_desktop::backend_directory("vulkan"),
        device: "Vulkan".into(),
    };
    compare_middle(&backend)
}

/// Requires native MIGraphX libraries and a GPU supported by its ROCm runtime.
#[test]
#[ignore]
fn rocm_middle_wav() -> Result<()> {
    let root = speech_desktop::backend_directory("rocm");
    let adapters = speech_rocm::devices(&root)?;
    ensure!(!adapters.is_empty(), "no compatible AMD MIGraphX GPU");
    for adapter in adapters {
        compare_middle(&speech_rocm::Rocm {
            directory: root.clone(),
            device: adapter.id,
        })?;
    }
    Ok(())
}

fn compare_middle(backend: &dyn Backend) -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let mut pcm = vec![];
    speech_audio::file(&root.join("middle.wav"), &AtomicBool::new(false), |p| {
        pcm.extend_from_slice(p);
        Ok(())
    })?;
    assert_eq!(pcm.len(), 8 * RATE);
    let models = backend.models()?;
    for id in ["ctc", "rnnt", "ssl"] {
        ensure!(models.iter().any(|m| m.id == id), "Missing test model {id}");
    }
    for m in models
        .into_iter()
        .filter(|m| ["ctc", "rnnt", "ssl"].contains(&m.id.as_str()))
    {
        for c in &m.batch_contexts {
            let suffix = if *c == 0 {
                String::new()
            } else {
                format!("_{c}ms")
            };
            let reference: serde_json::Value = serde_json::from_slice(&fs::read(
                root.join(format!("results/{}{suffix}.json", m.id)),
            )?)?;
            eprintln!("{} batch {c}", m.id);
            let result = backend.batch(&m, *c)?.segment(&pcm)?;
            assert_eq!(result.frames as u64, reference["frames"].as_u64().unwrap());
            match result.output {
                Output::Speech(t) => {
                    assert_eq!(t.e2e, reference["e2e"], "{} batch {c}", m.id);
                    assert_eq!(t.raw, reference["raw"]);
                }
                Output::Features { channels, values } => {
                    assert_eq!(channels, 768);
                    let bytes = fs::read(root.join("results/ssl.npy"))?;
                    let offset = 10 + u16::from_le_bytes(bytes[8..10].try_into()?) as usize;
                    let r: Vec<_> = bytes[offset..]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f64::from(f32::from_le_bytes(b)))
                        .collect();
                    assert_eq!(values.len(), r.len());
                    let (mut dot, mut a, mut b) = (0., 0., 0.);
                    for (&v, y) in values.iter().zip(r) {
                        let x = v as f64;
                        dot += x * y;
                        a += x * x;
                        b += y * y;
                    }
                    let cosine = dot / (a * b).sqrt();
                    eprintln!("{} SSL cosine {cosine:.8}", m.id);
                    ensure!(cosine > 0.9999, "SSL cosine mismatch: {cosine:.8}");
                }
            }
        }
        if m.stream_contexts.contains(&160) {
            let mut stream = backend.stream(&m, 160)?;
            for p in pcm.chunks(997) {
                stream.push(p)?;
            }
            let t = stream.finish()?;
            let r: serde_json::Value = serde_json::from_slice(
                &fs::read(root.join(format!("results/stream_{}.json", m.id)))
                    .context("stream reference")?,
            )?;
            assert_eq!(t.e2e, r["e2e"], "{} stream", m.id);
            assert_eq!(t.raw, r["raw"]);
        }
    }
    Ok(())
}

/// Compare the remaining streaming cache layouts on the same packet boundaries.
#[test]
#[ignore]
fn vulkan_stream_contexts() -> Result<()> {
    let reference = OpenVino {
        directory: directory(),
        device: std::env::var("SPEECH_TEST_DEVICE").unwrap_or("GPU".into()),
    };
    let vulkan = speech_vulkan::Vulkan {
        directory: speech_desktop::backend_directory("vulkan"),
        device: "Vulkan".into(),
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let mut pcm = vec![];
    speech_audio::file(&root.join("middle.wav"), &AtomicBool::new(false), |p| {
        pcm.extend_from_slice(p);
        Ok(())
    })?;
    let models = vulkan.models()?;
    let references = reference.models()?;
    for id in ["ctc", "rnnt"] {
        let model = models
            .iter()
            .find(|m| m.id == id)
            .context("missing Vulkan model")?;
        let expected = references
            .iter()
            .find(|m| m.id == id)
            .context("missing OpenVINO model")?;
        for context in [320, 640] {
            let mut actual = vulkan.stream(model, context)?;
            let mut baseline = reference.stream(expected, context)?;
            for chunk in pcm.chunks(997) {
                actual.push(chunk)?;
                baseline.push(chunk)?;
            }
            let actual = actual.finish()?;
            let baseline = baseline.finish()?;
            assert_eq!(
                (actual.raw, actual.e2e),
                (baseline.raw, baseline.e2e),
                "{id}, {context} ms"
            );
        }
    }
    Ok(())
}

/// Exercise the file-to-report path including the quiet cut and the final short segment.
#[test]
#[ignore]
fn long_file_report() -> Result<()> {
    let backend = OpenVino {
        directory: directory(),
        device: std::env::var("SPEECH_TEST_DEVICE").unwrap_or("GPU".into()),
    };
    compare_long_report(&backend, &backend.device)
}

#[test]
#[ignore]
fn vulkan_long_file_report() -> Result<()> {
    let backend = speech_vulkan::Vulkan {
        directory: speech_desktop::backend_directory("vulkan"),
        device: "Vulkan".into(),
    };
    compare_long_report(&backend, &backend.device)
}

fn compare_long_report(backend: &dyn Backend, device: &str) -> Result<()> {
    use speech_desktop::{run, Job, Source};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let temp = tempfile::tempdir()?;
    let audio = temp.path().join("повтор.wav");
    let status = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-stream_loop", "3", "-i"])
        .arg(root.join("middle.wav"))
        .arg(&audio)
        .status()?;
    ensure!(status.success(), "generating 32-second fixture");
    for id in ["ctc", "ssl"] {
        let model = backend
            .models()?
            .into_iter()
            .find(|m| m.id == id)
            .context("missing model")?;
        let output = temp.path().join(format!("{id}.json"));
        let job = Job {
            source: Source::File(audio.clone()),
            model,
            context: 0,
            streaming: false,
            output: output.clone(),
        };
        run(backend, device, job, &AtomicBool::new(false), |_, _| {})?;
        let report: serde_json::Value = serde_json::from_slice(&fs::read(&output)?)?;
        let segments = report["segments"].as_array().context("expected segments")?;
        assert_eq!(segments.len(), 2);
        assert!((25.0..30.0).contains(&segments[0]["end"].as_f64().unwrap()));
        assert_eq!(segments[1]["start"], segments[0]["end"]);
        assert_eq!(segments[1]["end"], 32.0);
        if id == "ssl" {
            let bytes = fs::read(output.with_extension("npy"))?;
            assert_eq!(&bytes[..6], b"\x93NUMPY");
            let offset = 10 + u16::from_le_bytes(bytes[8..10].try_into()?) as usize;
            assert_eq!(
                bytes.len() - offset,
                768 * report["frames"].as_u64().unwrap() as usize * 4
            );
        } else {
            assert!(!report["raw"].as_str().unwrap().is_empty());
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn selectable_devices() -> Result<()> {
    let root = speech_desktop::backend_directory("vulkan");
    let devices =
        speech_vulkan::named_devices(&root, Path::new(env!("CARGO_BIN_EXE_speech-desktop")))?;
    ensure!(!devices.is_empty(), "no Vulkan adapter");
    let recording = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/middle.wav");
    let mut backends: Vec<(String, String, Box<dyn Backend>)> = Vec::new();
    for d in devices {
        backends.push((
            format!("Vulkan {}", d.label),
            d.id.clone(),
            Box::new(speech_vulkan::Vulkan {
                directory: root.clone(),
                device: d.id,
            }),
        ));
    }
    for d in speech_openvino::devices()?
        .iter()
        .filter(|d| d.id == "CPU" || d.id.starts_with("GPU"))
    {
        backends.push((
            format!("OpenVINO {}", d.label),
            d.id.clone(),
            Box::new(OpenVino {
                directory: directory(),
                device: d.id.clone(),
            }),
        ));
    }
    let output = tempfile::tempdir()?;
    let reference: serde_json::Value = serde_json::from_slice(&fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/results/ctc.json"),
    )?)?;
    for (label, id, backend) in backends {
        let model = backend
            .models()?
            .into_iter()
            .find(|m| m.id == "ctc")
            .context("missing CTC")?;
        let job = speech_desktop::Job {
            model,
            source: speech_desktop::Source::File(recording.clone()),
            streaming: false,
            context: 0,
            output: output.path().join("result.json"),
        };
        let report = speech_desktop::run(
            backend.as_ref(),
            &id,
            job,
            &AtomicBool::new(false),
            |_, _| {},
        )?;
        eprintln!(
            "{label}: {:.3}s, {:?}",
            report["processing_seconds"].as_f64().unwrap(),
            report["execution_devices"]
        );
        assert_eq!(report["seconds"], 8.0);
        assert_eq!(report["e2e"], reference["e2e"]);
        assert_eq!(report["device"], id);
        assert!(report["execution_devices"].as_array().unwrap().iter().any(
            |v| v == &id || (id == "GPU" && v.as_str().is_some_and(|s| s.starts_with("GPU.")))
        ));
    }
    Ok(())
}

/// Requires FFmpeg, OpenVINO and both local RNN-T packs.
#[test]
#[ignore]
fn openvino_rnnt_int8_profiles() -> Result<()> {
    let backend = OpenVino {
        directory: directory(),
        device: std::env::var("SPEECH_TEST_DEVICE").unwrap_or_else(|_| "CPU".into()),
    };
    let models = backend.models()?;
    let original = models
        .iter()
        .find(|m| m.id == "rnnt")
        .context("missing rnnt")?;
    let int8 = models
        .iter()
        .find(|m| m.id == "rnnt-int8")
        .context("missing rnnt-int8")?;
    assert_eq!(int8.batch_contexts, [0, 160, 320, 640]);
    assert_eq!(int8.stream_contexts, [160, 320, 640]);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/middle.wav");
    let mut pcm = Vec::new();
    speech_audio::file(&path, &AtomicBool::new(false), |samples| {
        pcm.extend_from_slice(samples);
        Ok(())
    })?;
    assert_eq!(pcm.len(), 8 * RATE);
    let long = pcm.repeat(3);
    for &context in &int8.batch_contexts {
        for audio in [&pcm, &long] {
            let reference = backend.batch(original, context)?.segment(audio)?;
            let actual = backend.batch(int8, context)?.segment(audio)?;
            assert_eq!(reference.frames, actual.frames);
            let (Output::Speech(expected), Output::Speech(text)) =
                (reference.output, actual.output)
            else {
                anyhow::bail!("expected RNN-T transcripts");
            };
            eprintln!("batch {context} {}s", audio.len() / RATE);
            check_rnnt_text(&expected, &text)?;
        }
    }
    for &context in &int8.stream_contexts {
        let transcribe = |model| -> Result<_> {
            let mut stream = backend.stream(model, context)?;
            for block in pcm.chunks(997) {
                stream.push(block)?;
            }
            stream.finish()
        };
        eprintln!("stream {context}");
        check_rnnt_text(&transcribe(original)?, &transcribe(int8)?)?;
    }
    Ok(())
}

fn check_rnnt_text(
    expected: &speech_api::Transcript,
    actual: &speech_api::Transcript,
) -> Result<()> {
    eprintln!(
        "raw match: {}, e2e match: {}",
        expected.raw == actual.raw,
        expected.e2e == actual.e2e
    );
    for (reference, text) in [(&expected.raw, &actual.raw), (&expected.e2e, &actual.e2e)] {
        ensure!(!text.trim().is_empty(), "empty transcript");
        let words: Vec<_> = reference.split_whitespace().collect();
        let mut distance: Vec<_> = (0..=words.len()).collect();
        for word in text.split_whitespace() {
            let mut diagonal = distance[0];
            distance[0] += 1;
            for (i, &other) in words.iter().enumerate() {
                let cost = (diagonal + usize::from(word != other))
                    .min(1 + distance[i].min(distance[i + 1]));
                diagonal = distance[i + 1];
                distance[i + 1] = cost;
            }
        }
        let edits = distance[words.len()];
        ensure!(
            edits * 5 <= words.len(),
            "too many word edits ({edits}): {reference} -> {text}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU, CUDA adapter, prepared engines and reference recording"]
fn cuda_middle_wav() -> Result<()> {
    let root = speech_desktop::backend_directory("cuda");
    let devices = speech_cuda::devices(&root)?;
    ensure!(!devices.is_empty(), "no CUDA GPU");
    for adapter in devices {
        compare_middle(&speech_cuda::Cuda {
            directory: root.clone(),
            device: adapter.id,
        })?;
    }
    Ok(())
}
