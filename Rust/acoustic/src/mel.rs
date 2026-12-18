use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::sync::Arc;

pub const WINDOW: usize = 320;
pub const HOP: usize = 160;
pub const BANDS: usize = 64;
pub struct Mel {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    filters: Vec<Vec<(usize, f32)>>,
}
impl Mel {
    pub fn new() -> Self {
        let max_mel = 2595.0 * (1.0 + 8000.0 / 700.0_f32).log10();
        let edges: Vec<_> = (0..BANDS + 2)
            .map(|i| {
                700.0 * (10.0_f32.powf(max_mel * i as f32 / (BANDS + 1) as f32 / 2595.0) - 1.0)
            })
            .collect();
        let filters = edges
            .windows(3)
            .map(|b| {
                (0..=WINDOW / 2)
                    .filter_map(|k| {
                        let hz = k as f32 * 50.0;
                        let w = ((hz - b[0]) / (b[1] - b[0])).min((b[2] - hz) / (b[2] - b[1]));
                        (w > 0.0).then_some((k, w))
                    })
                    .collect()
            })
            .collect();
        Self {
            fft: FftPlanner::new().plan_fft_forward(WINDOW),
            window: (0..WINDOW)
                .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / WINDOW as f32).cos())
                .collect(),
            filters,
        }
    }
    pub fn features(&self, pcm: &[f32], physical: usize, pad: f32) -> (Vec<f32>, usize) {
        let mut out = vec![pad; BANDS * physical];
        let mut buf = vec![Complex32::default(); WINDOW];
        let mut power = [0.0; WINDOW / 2 + 1];
        let mut count = 0;
        for (i, frame) in pcm.windows(WINDOW).step_by(HOP).take(physical).enumerate() {
            for ((x, s), w) in buf.iter_mut().zip(frame).zip(&self.window) {
                *x = Complex32::new(s * w, 0.0);
            }
            self.fft.process(&mut buf);
            for (p, z) in power.iter_mut().zip(&buf) {
                *p = z.norm_sqr();
            }
            for (b, weights) in self.filters.iter().enumerate() {
                let energy: f32 = weights.iter().map(|&(k, w)| power[k] * w).sum();
                out[b * physical + i] = energy.clamp(1e-9, 1e9).ln();
            }
            count += 1;
        }
        (out, count)
    }
}
