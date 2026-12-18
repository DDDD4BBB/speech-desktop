use anyhow::{ensure, Result};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

const TARGET_RATE: u32 = 16_000;

pub(super) struct Converter {
    filter: Option<SincFixedIn<f32>>,
    input: Vec<f32>,
    rate: u32,
    received: u64,
    emitted: u64,
}

impl Converter {
    pub fn new(rate: u32) -> Result<Self> {
        ensure!(rate > 0, "Invalid microphone sample rate");
        let filter = if rate == TARGET_RATE {
            None
        } else {
            let params = SincInterpolationParameters {
                sinc_len: 128,
                f_cutoff: 0.94,
                interpolation: SincInterpolationType::Linear,
                oversampling_factor: 128,
                window: WindowFunction::BlackmanHarris2,
            };
            Some(SincFixedIn::new(
                f64::from(TARGET_RATE) / f64::from(rate),
                1.0,
                params,
                (rate as usize / 100).max(256),
                1,
            )?)
        };
        Ok(Self {
            filter,
            input: Vec::new(),
            rate,
            received: 0,
            emitted: 0,
        })
    }

    pub fn push(
        &mut self,
        mut pcm: &[f32],
        consume: &mut impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let Some(filter) = &mut self.filter else {
            return consume(pcm);
        };
        self.received += pcm.len() as u64;
        let block = filter.input_frames_next();
        while !pcm.is_empty() {
            let take = (block - self.input.len()).min(pcm.len());
            self.input.extend_from_slice(&pcm[..take]);
            pcm = &pcm[take..];
            if self.input.len() == block {
                let output = filter.process(&[&self.input], None)?;
                consume(&output[0])?;
                self.emitted += output[0].len() as u64;
                self.input.clear();
            }
        }
        Ok(())
    }

    pub fn finish(mut self, consume: &mut impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let Some(filter) = &mut self.filter else {
            return Ok(());
        };
        let expected = (self.received * u64::from(TARGET_RATE) + u64::from(self.rate / 2))
            / u64::from(self.rate);
        // Drain the partial input and filter tail, excluding any added silence from the report.
        while self.emitted < expected {
            self.input.resize(filter.input_frames_next(), 0.0);
            let output = filter.process(&[&self.input], None)?;
            let take = (expected - self.emitted).min(output[0].len() as u64) as usize;
            consume(&output[0][..take])?;
            self.emitted += take as u64;
            self.input.clear();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::microphone::mono;
    use std::f32::consts::TAU;

    fn convert(rate: u32, signal: &[f32], packet: usize) -> Vec<f32> {
        let mut c = Converter::new(rate).unwrap();
        let mut out = vec![];
        let mut append = |x: &[f32]| {
            out.extend_from_slice(x);
            Ok(())
        };
        for chunk in signal.chunks(packet) {
            c.push(chunk, &mut append).unwrap();
        }
        c.finish(&mut append).unwrap();
        out
    }
    #[test]
    fn channels_and_numeric_formats() {
        assert_eq!(
            mono(&[0u16, 32768, 65535, 32768], 2),
            [-0.5, 32767.0 / 65536.0]
        );
        assert_eq!(mono(&[0.5f64, 0.25, 0.0, -0.25], 4), [0.125]);
        assert_eq!(mono(&[i32::MIN, 0], 1), [-1.0, 0.0]);
    }
    #[test]
    fn preserves_duration_and_pitch_across_packet_boundaries() {
        for rate in [8000, 16000, 22050, 44100, 48000, 96000, 192000] {
            let sine = |n: usize, r: u32| (TAU * 500.0 * n as f32 / r as f32).sin();
            let input: Vec<_> = (0..rate as usize + 17).map(|n| sine(n, rate)).collect();
            let output = convert(rate, &input, 107);
            assert_eq!(output, convert(rate, &input, 8192));
            assert_eq!(
                output.len(),
                (input.len() * 16000 + rate as usize / 2) / rate as usize
            );
            if rate == 16000 {
                assert_eq!(input, output);
            }
            let power = output[128..15872].iter().map(|v| v * v).sum::<f32>() / 15744.0;
            assert!((power - 0.5).abs() < 0.01);
            let crossings = output[128..15872]
                .windows(2)
                .filter(|s| s[0] <= 0.0 && s[1] > 0.0)
                .count();
            assert!((491..=493).contains(&crossings));
        }
    }
    #[test]
    fn rejects_aliases_and_flushes_short_recordings() {
        let tone: Vec<_> = (0..4800)
            .map(|n| (TAU * 12_000.0 * n as f32 / 48_000.0).sin())
            .collect();
        assert!(convert(48000, &tone, 19)[100..1500]
            .iter()
            .all(|v| v.abs() < 0.01));
        assert!(convert(44100, &[], 8).is_empty());
        let tail = convert(44100, &[0.8; 40], 7);
        assert_eq!(tail.len(), 15);
        assert!(tail.iter().copied().sum::<f32>() > 8.0);
    }
}
