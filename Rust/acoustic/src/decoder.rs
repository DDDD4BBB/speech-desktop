use crate::{Graph, Runtime, TensorData};
use anyhow::{ensure, Context, Result};

use sentencepiece_rs::SentencePieceProcessor;
use serde_json::Value;
use std::path::Path;

fn best(scores: &[f32]) -> Result<usize> {
    let mut iter = scores.iter().enumerate();
    let mut winner = iter.next().context("empty vocabulary")?;
    for item in iter {
        if item.1 > winner.1 {
            winner = item
        }
    }
    Ok(winner.0)
}
pub enum Head<G: Graph> {
    Ctc {
        graph: Option<G>,
        vocab: Vec<String>,
        previous: Option<usize>,
        text: String,
    },
    Rnnt {
        predict: G,
        joint: G,
        tokenizer: Box<SentencePieceProcessor>,
        limit: usize,
        tokens: Vec<usize>,
    },
}
impl<G: Graph> Head<G> {
    pub fn load<R: Runtime<Graph = G>>(
        rt: &mut R,
        root: &Path,
        graphs: &Path,
        cfg: &Value,
        name: &str,
        stream: bool,
    ) -> Result<Self> {
        let dec = &cfg["decodings"][name];
        if cfg["model_name"] == "ctc" {
            let vocab = serde_json::from_value(dec["vocabulary"].clone())?;
            let graph = if stream {
                Some(rt.graph(&graphs.join(format!("{name}.{}", R::EXT)))?)
            } else {
                None
            };
            return Ok(Self::Ctc {
                graph,
                vocab,
                previous: None,
                text: String::new(),
            });
        }
        let tokenizer = SentencePieceProcessor::open(root.join(format!("{name}_tokenizer.model")))?;
        let mut head = Self::Rnnt {
            predict: rt.graph(&graphs.join(format!("{name}_predict.{}", R::EXT)))?,
            joint: rt.graph(&graphs.join(format!("{name}_joint.{}", R::EXT)))?,
            tokenizer: Box::new(tokenizer),
            limit: dec["max_symbols_per_step"]
                .as_u64()
                .context("missing RNN-T limit")? as usize,
            tokens: vec![],
        };
        head.reset()?;
        Ok(head)
    }
    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::Ctc { previous, text, .. } => {
                *previous = None;
                text.clear();
            }
            Self::Rnnt {
                predict,
                tokenizer,
                tokens,
                ..
            } => {
                tokens.clear();
                predict.zero(1)?;
                predict.scalar(0, tokenizer.model().vocab_size() as i64)?;
                predict.infer()?;
                predict.carry(1)?;
            }
        }
        Ok(())
    }
    pub fn decode(&mut self, t: &G::Tensor, valid: usize) -> Result<()> {
        match self {
            Self::Ctc {
                graph,
                vocab,
                previous,
                text,
            } => {
                let labels: Vec<usize> = if let Some(head) = graph {
                    head.copy(0, t)?;
                    head.infer()?;
                    let scores = head.output(0)?;
                    scores
                        .floats()?
                        .chunks_exact(vocab.len() + 1)
                        .take(valid)
                        .map(best)
                        .collect::<Result<_>>()?
                } else {
                    t.integers()?
                        .iter()
                        .take(valid)
                        .map(|&i| i as usize)
                        .collect()
                };
                ensure!(labels.len() == valid, "invalid CTC output length");
                for id in labels {
                    if id != vocab.len() && *previous != Some(id) {
                        text.push_str(vocab.get(id).context("invalid CTC token")?);
                    }
                    *previous = Some(id);
                }
            }
            Self::Rnnt {
                predict,
                joint,
                tokenizer,
                limit,
                tokens,
            } => {
                let dims = t.dims()?;
                ensure!(
                    dims.len() == 3 && dims[0] == 1 && valid <= dims[2] as usize,
                    "invalid encoder shape"
                );
                let width = dims[2] as usize;
                let mut frame = vec![0.0; dims[1] as usize];
                let encoded = t.floats()?;
                for time in 0..valid {
                    for (dst, channel) in frame.iter_mut().zip(encoded.chunks_exact(width)) {
                        *dst = channel[time];
                    }
                    joint.put_f32(0, &frame)?;
                    for _ in 0..*limit {
                        joint.copy(1, &predict.output(0)?)?;
                        joint.infer()?;
                        let id = best(joint.output(0)?.floats()?)?;
                        if id == tokenizer.model().vocab_size() {
                            break;
                        }
                        tokens.push(id);
                        predict.scalar(0, id as i64)?;
                        predict.infer()?;
                        predict.carry(1)?;
                    }
                }
            }
        }
        Ok(())
    }
    pub fn text(&self) -> Result<String> {
        Ok(match self {
            Self::Ctc { text, .. } => text.clone(),
            Self::Rnnt {
                tokens, tokenizer, ..
            } => tokenizer.decode_ids(tokens)?,
        })
    }
}
