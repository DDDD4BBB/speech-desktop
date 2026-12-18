#![doc = include_str!("../README.md")]

mod decoder;
mod graph;
pub use graph::{Graph, Runtime, TensorData};
mod mel;
use anyhow::{bail, ensure, Context, Result};
use decoder::Head;

use mel::{Mel, HOP, WINDOW};
use serde_json::Value;
use speech_api::{Batch, Model, Output, Segment, Stream, Transcript};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn config(model: &Path) -> Result<Value> {
    Ok(serde_json::from_slice::<Value>(&fs::read(model.join("config.json"))?)?["cfg"].clone())
}
fn profiles<R: Runtime>(dir: &Path, context: u32) -> Result<Vec<(usize, PathBuf)>> {
    let mut out = vec![];
    for entry in dir.read_dir()? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) != Some(R::EXT) {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if let Some(width) = stem
            .strip_prefix("encoder_")
            .and_then(|s| s.strip_suffix(&format!("_{context}")))
            .and_then(|s| s.parse().ok())
        {
            if R::installed(&path) {
                out.push((width, path));
            }
        }
    }
    out.sort();
    Ok(out)
}
fn heads<R: Runtime>(
    rt: &mut R,
    model: &Model,
    dir: &Path,
    cfg: &Value,
    stream: bool,
) -> Result<Vec<Head<R::Graph>>> {
    if cfg["model_name"] == "ssl" {
        return Ok(vec![]);
    }
    ensure!(
        cfg["model_name"] == "ctc" || cfg["model_name"] == "rnnt",
        "unsupported GigaAM variant"
    );
    ["e2e", "raw"]
        .iter()
        .map(|name| Head::load(rt, &model.path, dir, cfg, name, stream))
        .collect()
}
fn transcript<G: Graph>(heads: &[Head<G>]) -> Result<Transcript> {
    Ok(Transcript {
        e2e: heads[0].text()?,
        raw: heads[1].text()?,
    })
}
/// Сканирует `directory/models` и возвращает пакеты в порядке идентификаторов.
///
/// # Errors
///
/// Возвращает ошибку при чтении каталогов пакетов и профилей.
pub fn models<R: Runtime>(directory: &Path) -> Result<Vec<Model>> {
    let mut out = vec![];
    for entry in directory.join("models").read_dir()? {
        let entry = entry?;
        let path = entry.path();
        if !path.join("config.json").is_file() {
            continue;
        }
        let mut batch_contexts = vec![];
        let mut stream_contexts = vec![];
        for c in [0, 160, 320, 640] {
            if !profiles::<R>(&path, c)?.is_empty() {
                batch_contexts.push(c);
            }
            if c != 0 && R::installed(&path.join(format!("stream_{c}ms/step.{}", R::EXT))) {
                stream_contexts.push(c);
            }
        }
        out.push(Model {
            id: entry.file_name().to_string_lossy().into_owned(),
            path,
            batch_contexts,
            stream_contexts,
        });
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}
/// Загружает графы одного потокового контекста и создаёт сессию с собственным состоянием.
///
/// # Errors
///
/// Возвращает ошибку, если контекст, конфигурация, графы, токенизаторы или устройство недоступны.
pub fn stream<R: Runtime>(device: &str, m: &Model, c: u32) -> Result<Box<dyn Stream>> {
    ensure!(m.stream_contexts.contains(&c), "stream context unavailable");
    let cfg = config(&m.path)?;
    let dir = m.path.join(format!("stream_{c}ms"));
    let mut rt = R::new(device, &m.path)?;
    let front = rt.graph(&dir.join(format!("frontend.{}", R::EXT)))?;
    let width = front.width(0)?;
    Ok(Box::new(Live {
        front,
        step: rt.graph(&dir.join(format!("step.{}", R::EXT)))?,
        heads: heads(&mut rt, m, &dir, &cfg, true)?,
        mel: Mel::new(),
        pcm: vec![],
        width,
    }))
}
/// Готовит декодеры и пакетную сессию. Энкодер выбирается по длине сегмента.
///
/// # Errors
///
/// Возвращает ошибку при отсутствии контекста, некорректном пакете или сбое рантайма.
pub fn batch<R: Runtime>(device: &str, m: &Model, c: u32) -> Result<Box<dyn Batch>> {
    ensure!(m.batch_contexts.contains(&c), "batch context unavailable");
    let mut rt = R::new(device, &m.path)?;
    let cfg = config(&m.path)?;
    Ok(Box::new(Offline {
        heads: heads(&mut rt, m, &m.path, &cfg, false)?,
        ctc: cfg["model_name"] == "ctc",
        rt,
        profiles: profiles::<R>(&m.path, c)?,
        cached: None,
        preloaded: Vec::new(),
        mel: Mel::new(),
    }))
}
struct Offline<R: Runtime> {
    heads: Vec<Head<R::Graph>>,
    ctc: bool,
    rt: R,
    profiles: Vec<(usize, PathBuf)>,
    cached: Option<(usize, R::Graph)>,
    preloaded: Vec<R::Graph>,
    mel: Mel,
}
impl<R: Runtime> Batch for Offline<R> {
    fn preload(&mut self) -> Result<()> {
        ensure!(
            !self.profiles.is_empty(),
            "batch encoder profiles unavailable"
        );
        if self.preloaded.is_empty() {
            let graphs = self
                .profiles
                .iter()
                .map(|(_, path)| self.rt.graph(path))
                .collect::<Result<_>>()?;
            self.preloaded = graphs;
            self.cached = None;
        }
        Ok(())
    }

    fn segment(&mut self, pcm: &[f32]) -> Result<Segment> {
        ensure!(pcm.len() >= WINDOW, "minimum segment is 20 ms");
        let count = (pcm.len() - WINDOW) / HOP + 1;
        let (index, (width, path)) = self
            .profiles
            .iter()
            .enumerate()
            .find(|(_, (n, _))| *n >= count)
            .with_context(|| {
                format!("No batch graph for {count} frames; export a 2999-frame profile")
            })?;
        let enc = if let Some(graph) = self.preloaded.get_mut(index) {
            graph
        } else {
            if self.cached.as_ref().map(|p| p.0) != Some(*width) {
                self.cached = Some((*width, self.rt.graph(path)?));
            }
            &mut self.cached.as_mut().context("missing compiled encoder")?.1
        };
        // Include windows that straddle the zero-padded PCM tail in a static profile.
        let mut padded = pcm.to_vec();
        padded.resize((pcm.len() + WINDOW).min((*width - 1) * HOP + WINDOW), 0.0);
        let (features, _) = self.mel.features(&padded, *width, 1e-9_f32.ln());
        enc.put_f32(0, &features)?;
        enc.scalar(1, count as i64)?;
        enc.infer()?;
        let frames = usize::try_from(enc.output(0)?.integers()?[0])?;
        let output = if self.heads.is_empty() {
            let t = enc.output(1)?;
            let dims = t.dims()?;
            ensure!(
                dims.len() == 3 && frames <= dims[2] as usize && dims[2] > 0,
                "invalid SSL dimensions"
            );
            let values = t
                .floats()?
                .chunks_exact(dims[2] as usize)
                .flat_map(|ch| ch[..frames].iter().copied())
                .collect::<Vec<_>>();
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "non-finite SSL features"
            );
            Output::Features {
                channels: dims[1] as usize,
                values,
            }
        } else {
            for (i, h) in self.heads.iter_mut().enumerate() {
                h.reset()?;
                h.decode(&enc.output(if self.ctc { i + 1 } else { 1 })?, frames)?;
            }
            Output::Speech(transcript(&self.heads)?)
        };
        Ok(Segment {
            frames,
            output,
            execution_devices: enc.devices().to_vec(),
        })
    }
}
struct Live<G: Graph> {
    front: G,
    step: G,
    heads: Vec<Head<G>>,
    mel: Mel,
    pcm: Vec<f32>,
    width: usize,
}
impl<G: Graph> Live<G> {
    fn finalize(&mut self) -> Result<Transcript> {
        if self.pcm.len() >= WINDOW {
            self.block()?;
        }
        transcript(&self.heads)
    }

    fn block(&mut self) -> Result<()> {
        let (features, count) = self.mel.features(&self.pcm, self.width, 0.0);
        if count == 0 {
            bail!("empty feature block")
        }
        self.front.put_f32(0, &features)?;
        self.front.scalar(1, count as i64)?;
        self.front.infer()?;
        self.front.carry(2)?;
        for i in 0..2 {
            self.step.copy(i, &self.front.output(i)?)?;
        }
        self.step.infer()?;
        self.step.carry(2)?;
        let encoded = self.step.output(0)?;
        let valid = usize::try_from(self.step.output(1)?.integers()?[0])?;
        for h in &mut self.heads {
            h.decode(&encoded, valid)?;
        }
        self.pcm.drain(..count * HOP);
        Ok(())
    }
}
impl<G: Graph> Stream for Live<G> {
    fn push(&mut self, pcm: &[f32]) -> Result<Transcript> {
        self.pcm.extend_from_slice(pcm);
        while self.pcm.len() >= self.width * HOP + WINDOW - HOP {
            self.block()?;
        }
        transcript(&self.heads)
    }
    fn finish(mut self: Box<Self>) -> Result<Transcript> {
        self.finalize()
    }

    fn finish_and_reset(&mut self) -> Result<Transcript> {
        let text = self.finalize()?;
        self.pcm.clear();
        self.front.zero(2)?;
        self.step.zero(2)?;
        for head in &mut self.heads {
            head.reset()?;
        }
        Ok(text)
    }
}
