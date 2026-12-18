use super::*;
use anyhow::Result;
use serde_json::json;
use speech_api::{Batch, Output, Segment, Stream, RATE};
use std::{fs, path::Path};

struct TestBackend;
struct TestStream(usize);
fn words(s: &str) -> Transcript {
    Transcript {
        raw: s.into(),
        e2e: s.into(),
    }
}
fn segment(output: Output, frames: usize) -> Segment {
    Segment {
        output,
        frames,
        execution_devices: vec!["test".into()],
    }
}
impl Batch for TestBackend {
    fn segment(&mut self, _: &[f32]) -> Result<Segment> {
        Ok(segment(Output::Speech(words(" слово ")), 1))
    }
}
impl Stream for TestStream {
    fn push(&mut self, pcm: &[f32]) -> Result<Transcript> {
        self.0 += pcm.len();
        Ok(words(&self.0.to_string()))
    }
    fn finish(self: Box<Self>) -> Result<Transcript> {
        Ok(words(&format!("{}!", self.0)))
    }
}
impl Backend for TestBackend {
    fn models(&self) -> Result<Vec<Model>> {
        Ok(vec![])
    }
    fn batch(&self, _: &Model, _: u32) -> Result<Box<dyn Batch>> {
        Ok(Box::new(TestBackend))
    }
    fn stream(&self, _: &Model, _: u32) -> Result<Box<dyn Stream>> {
        Ok(Box::new(TestStream(0)))
    }
}
fn job(dir: &Path, streaming: bool) -> Job {
    Job {
        source: Source::File("in.wav".into()),
        output: dir.join("nested/test.json"),
        context: if streaming { 160 } else { 0 },
        streaming,
        model: Model {
            id: "example".into(),
            path: PathBuf::new(),
            batch_contexts: vec![0],
            stream_contexts: vec![160],
        },
    }
}

#[test]
fn streaming_stop_flushes_and_saves_latest_hypothesis() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut job = job(temp.path(), true);
    job.source = Source::Microphone(None);
    let stop = AtomicBool::new(false);
    let mut updates = vec![];
    let report = run_with_reader(
        &TestBackend,
        "device",
        &job,
        &stop,
        |push| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            push(&[0.; 100])?;
            push(&[0.; 60])?;
            stop.store(true, Ordering::Relaxed);
            Ok(())
        },
        |text, t| updates.push((text.raw.clone(), t)),
    )?;
    assert_eq!(
        updates,
        vec![
            ("100".into(), 100. / RATE as f64),
            ("160".into(), 0.01),
            ("160!".into(), 0.01)
        ]
    );
    let processing = report["processing_seconds"].as_f64().unwrap();
    assert!(processing >= 0.020);
    assert_eq!(
        report,
        json!({"processing_seconds":processing,"input":"mic","device":"device","variant":"example","future_context_ms":160,"seconds":0.01,"raw":"160!","e2e":"160!"})
    );
    assert_eq!(
        report,
        serde_json::from_slice::<Value>(&fs::read(job.output)?)?
    );
    Ok(())
}

#[test]
fn text_result_contains_only_the_punctuated_transcript_and_preserves_existing_files() -> Result<()>
{
    let temp = tempfile::tempdir()?;
    let mut job = job(temp.path(), false);
    job.output = temp.path().join("test.txt");
    let mut report = Report::new(&job, "test");
    report.transcript = Transcript {
        raw: "привет мир".into(),
        e2e: "Привет, мир!".into(),
    };

    report.save(&job.output)?;
    assert_eq!(fs::read_to_string(&job.output)?, "Привет, мир!");
    assert_eq!(fs::read_dir(temp.path())?.count(), 1);
    report.transcript.e2e = "Другой текст.".into();
    assert!(report.save(&job.output).is_err());
    assert_eq!(fs::read_to_string(&job.output)?, "Привет, мир!");
    Ok(())
}

#[test]
fn cancel_during_final_batch_segment_preserves_existing_report() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut job = job(temp.path(), false);
    job.output = temp.path().join("previous.json");
    fs::write(&job.output, b"previous")?;
    let stop = AtomicBool::new(false);
    let result = run_with_reader(
        &TestBackend,
        "test",
        &job,
        &stop,
        |push| push(&[0.; 320]),
        |_, _| stop.store(true, Ordering::Relaxed),
    );
    assert!(result.unwrap_err().to_string().contains("отменена"));
    assert_eq!(fs::read(job.output)?, b"previous");
    Ok(())
}

#[test]
fn read_error_does_not_publish_partial_stream() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let job = job(temp.path(), true);
    let result = run_with_reader(
        &TestBackend,
        "test",
        &job,
        &AtomicBool::new(false),
        |push| {
            push(&[0.; 320])?;
            anyhow::bail!("input disconnected")
        },
        |_, _| {},
    );
    assert_eq!(result.unwrap_err().to_string(), "input disconnected");
    assert!(!job.output.exists());
    Ok(())
}

#[test]
fn batch_splits_on_quiet_window_and_joins_transcripts() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let job = job(temp.path(), false);
    let mut pcm = vec![1.; 31 * RATE];
    let start = 25 * RATE + 3 * 640;
    pcm[start..start + 640].fill(0.);
    let report = run_with_reader(
        &TestBackend,
        "test",
        &job,
        &AtomicBool::new(false),
        |push| pcm.chunks(997).try_for_each(push),
        |_, _| {},
    )?;
    assert_eq!(report["raw"], "слово слово");
    assert_eq!(
        report["segments"][0]["end"],
        (start + 320) as f64 / RATE as f64
    );
    assert_eq!(report["segments"][0]["end"], report["segments"][1]["start"]);
    assert_eq!(report["segments"][1]["end"], 31.0);
    assert_eq!(report["segments"][1]["raw"], " слово ");
    assert_eq!(report["frames"], 2);
    Ok(())
}

#[test]
fn ssl_segments_are_joined_along_the_time_axis() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let job = job(temp.path(), false);
    let mut report = Report::new(&job, "test");
    for (frames, values) in [(2, vec![1., 2., 10., 20.]), (1, vec![3., 30.])] {
        report.append(
            segment(
                Output::Features {
                    channels: 2,
                    values,
                },
                frames,
            ),
            320,
        )?;
    }
    assert_eq!(report.save(&job.output)?["shape"], json!([2, 3]));
    let bytes = fs::read(job.output.with_extension("npy"))?;
    let offset = 10 + usize::from(u16::from_le_bytes(bytes[8..10].try_into()?));
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    assert!(std::str::from_utf8(&bytes[10..offset])?.contains("(2, 3)"));
    let expected: Vec<_> = [1f32, 2., 3., 10., 20., 30.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(bytes[offset..], expected);
    Ok(())
}

#[test]
fn malformed_features_leave_the_previous_segment_intact() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let job = job(temp.path(), false);
    let mut report = Report::new(&job, "test");
    report.append(
        segment(
            Output::Features {
                channels: 2,
                values: vec![1., 2.],
            },
            1,
        ),
        320,
    )?;
    for bad in [
        Output::Features {
            channels: 1,
            values: vec![1.],
        },
        Output::Features {
            channels: 2,
            values: vec![1.],
        },
        Output::Speech(words("invalid")),
    ] {
        assert!(report.append(segment(bad, 1), 320).is_err());
    }
    let saved = report.save(&job.output)?;
    assert_eq!(saved["seconds"], 0.02);
    assert_eq!(saved["shape"], json!([2, 1]));
    assert!(saved.get("segments").is_none());
    Ok(())
}
