use anyhow::Result;

const SAMPLES_PER_SECOND: usize = 16_000;
const MAX_SEGMENT: usize = 30 * SAMPLES_PER_SECOND;
const SEARCH_START: usize = 25 * SAMPLES_PER_SECOND;
const ENERGY_WINDOW: usize = 40 * SAMPLES_PER_SECOND / 1000;

/// Буферизует моно PCM для разбиения записи на сегменты до 30 секунд.
#[derive(Default)]
pub struct Chunks(Vec<f32>);
impl Chunks {
    /// Добавляет отсчёты и передаёт готовые сегменты в `emit`.
    ///
    /// # Errors
    ///
    /// Передаёт ошибку обработчика сегмента вызывающему коду.
    pub fn push(
        &mut self,
        samples: &[f32],
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        self.0.extend_from_slice(samples);
        while self.0.len() > MAX_SEGMENT {
            let mut best = (f32::INFINITY, 0);
            for (i, w) in self.0[SEARCH_START..MAX_SEGMENT]
                .as_chunks::<ENERGY_WINDOW>()
                .0
                .iter()
                .enumerate()
            {
                let energy = w.iter().map(|x| x * x).sum();
                if energy < best.0 {
                    best = (energy, i);
                }
            }
            let cut = SEARCH_START + best.1 * ENERGY_WINDOW + ENERGY_WINDOW / 2;
            emit(&self.0[..cut])?;
            self.0.drain(..cut);
        }
        Ok(())
    }
    /// Однократно передаёт остаток в `emit`, в том числе пустой срез для пустого входа.
    ///
    /// # Errors
    ///
    /// Возвращает ошибку обработчика.
    pub fn finish(self, emit: impl FnOnce(&[f32]) -> Result<()>) -> Result<()> {
        emit(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exactly_thirty_seconds_stays_one_segment() -> Result<()> {
        let mut chunks = Chunks::default();
        for packet in vec![0.25; MAX_SEGMENT].chunks(257) {
            chunks.push(packet, |_| panic!("split before end of file"))?;
        }
        chunks.finish(|last| {
            assert_eq!(last.len(), MAX_SEGMENT);
            assert!(last.iter().all(|&s| s == 0.25));
            Ok(())
        })
    }
}
