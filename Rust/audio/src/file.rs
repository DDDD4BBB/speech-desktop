use anyhow::{ensure, Context, Result};
use std::{
    io::Read,
    path::Path,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
};

struct Decoder(Child);
impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
/// Декодирует первую аудиодорожку через FFmpeg и передаёт PCM в `consume` до конца или остановки.
///
/// # Errors
///
/// Возвращает ошибку запуска, чтения, декодирования или обработчика PCM.
pub fn file(
    path: &Path,
    stop: &AtomicBool,
    mut consume: impl FnMut(&[f32]) -> Result<()>,
) -> Result<()> {
    let mut command = Command::new("ffmpeg");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = Decoder(
        command
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(path)
            .args([
                "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .context("Запуск FFmpeg")?,
    );
    let mut pipe = child.0.stdout.take().context("stdout FFmpeg")?;
    let mut buf = [0; 10240];
    let mut tail = 0;
    while !stop.load(Ordering::Relaxed) {
        let n = pipe.read(&mut buf[tail..])?;
        if n == 0 {
            ensure!(
                tail == 0 && child.0.wait()?.success(),
                "FFmpeg завершился с ошибкой"
            );
            break;
        }
        let len = n + tail;
        let valid = len / 4 * 4;
        let pcm = buf[..valid]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect::<Vec<_>>();
        consume(&pcm)?;
        buf.copy_within(valid..len, 0);
        tail = len - valid;
    }
    Ok(())
}
