use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use speech_api::{Output, Segment, Transcript, RATE};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn npy(path: &Path, channels: &[Vec<f32>]) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}",
        channels.len(),
        channels[0].len()
    );
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(padding));
    header.push('\n');
    out.write_all(b"\x93NUMPY\x01\x00")?;
    out.write_all(&(header.len() as u16).to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    for row in channels {
        for x in row {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

pub(super) struct Report {
    started: std::time::Instant,
    metadata: Value,
    segments: Vec<Value>,
    frames: usize,
    embeddings: Vec<Vec<f32>>,
    pub transcript: Transcript,
    pub samples: usize,
}

impl Report {
    pub fn new(job: &crate::Job, device: &str) -> Self {
        let source = match &job.source {
            crate::Source::VideoUrl(url) => url.as_str().into(),
            crate::Source::File(path) => path.to_string_lossy(),
            #[cfg(windows)]
            crate::Source::SystemAudio => "system-audio".into(),
            crate::Source::Microphone(name) => name.as_deref().unwrap_or("mic").into(),
        };
        let mut metadata = json!({"variant": job.model.id, "device": device,
            "future_context_ms": (job.context != 0).then_some(job.context)});
        metadata[if job.streaming { "input" } else { "audio" }] = json!(source);
        Self {
            started: std::time::Instant::now(),
            metadata,
            segments: vec![],
            frames: 0,
            embeddings: vec![],
            transcript: Transcript::default(),
            samples: 0,
        }
    }

    pub fn seconds(&self) -> f64 {
        self.samples as f64 / RATE as f64
    }

    pub fn append(&mut self, segment: Segment, sample_count: usize) -> Result<()> {
        let end = self.samples + sample_count;
        let mut entry = json!({"start": self.seconds(), "end": end as f64 / RATE as f64, "frames": segment.frames});
        match segment.output {
            Output::Speech(text) => {
                ensure!(self.embeddings.is_empty(), "backend changed output type");
                for (key, dst, src) in [
                    ("raw", &mut self.transcript.raw, text.raw),
                    ("e2e", &mut self.transcript.e2e, text.e2e),
                ] {
                    if !src.trim().is_empty() {
                        if !dst.is_empty() {
                            dst.push(' ');
                        }
                        dst.push_str(src.trim());
                    }
                    entry[key] = Value::String(src);
                }
            }
            Output::Features { channels, values } => {
                ensure!(
                    channels > 0 && channels.checked_mul(segment.frames) == Some(values.len()),
                    "invalid SSL shape"
                );
                if self.embeddings.is_empty() {
                    ensure!(self.segments.is_empty(), "backend changed output type");
                    self.embeddings.resize_with(channels, Vec::new);
                }
                ensure!(
                    self.embeddings.len() == channels,
                    "SSL channel count changed"
                );
                for (i, row) in self.embeddings.iter_mut().enumerate() {
                    row.extend_from_slice(&values[i * segment.frames..(i + 1) * segment.frames]);
                }
                entry["shape"] = json!([channels, segment.frames]);
            }
        }
        self.metadata["execution_devices"] = json!(segment.execution_devices);
        self.segments.push(entry);
        self.frames += segment.frames;
        self.samples = end;
        Ok(())
    }

    pub fn save(&mut self, path: &Path) -> Result<Value> {
        let text_output = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"));
        ensure!(
            !text_output || self.embeddings.is_empty(),
            "The selected model produces audio features instead of text"
        );
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(dir)?;
        self.metadata["processing_seconds"] = json!(self.started.elapsed().as_secs_f64());
        self.metadata["seconds"] = json!(self.seconds());
        if !self.segments.is_empty() {
            self.metadata["frames"] = json!(self.frames);
        }
        if self.segments.len() > 1 {
            self.metadata["segments"] = Value::Array(std::mem::take(&mut self.segments));
        }
        if self.embeddings.is_empty() {
            self.metadata["raw"] = json!(self.transcript.raw);
            self.metadata["e2e"] = json!(self.transcript.e2e);
        } else {
            self.metadata["shape"] = json!([self.embeddings.len(), self.frames]);
            npy(&path.with_extension("npy"), &self.embeddings)?;
        }
        if text_output {
            let mut file =
                tempfile::NamedTempFile::new_in(dir).with_context(|| path.display().to_string())?;
            file.write_all(self.transcript.e2e.as_bytes())
                .with_context(|| path.display().to_string())?;
            file.persist_noclobber(path)
                .with_context(|| path.display().to_string())?;
        } else {
            fs::write(path, serde_json::to_vec_pretty(&self.metadata)?)
                .with_context(|| path.display().to_string())?;
        }
        Ok(self.metadata.take())
    }
}
