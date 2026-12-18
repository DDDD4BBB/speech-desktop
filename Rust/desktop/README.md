# speech-desktop

Библиотечная часть приложения Slint определяет расположение пакетов и повторно экспортирует `run`, `Job` и `Source` из `speech-workflow`. Сам интерфейс запускается бинарным файлом `speech-desktop`.

`backend_directory` сначала проверяет `SPEECH_BACKENDS`, затем каталог `backends` рядом с исполняемым файлом и в конце использует дерево разработки. `directory` возвращает путь для OpenVINO. Обе функции вычисляют путь. Установленные модели перечисляет выбранный бэкенд.

```rust
let path = speech_desktop::backend_directory("rocm");
assert!(path.ends_with("rocm"));
```

## Распознавание файла через OpenVINO

Пример требует доступного OpenVINO Runtime, FFmpeg в `PATH`, установленной CTC-модели и файла `recording.wav`. Для своего UI выполняйте этот код в рабочем потоке.

```no_run
use anyhow::{Context, Result};
use speech_api::Backend;
use speech_desktop::{directory, run, Job, Source};
use speech_openvino::{devices, OpenVino};
use std::sync::atomic::AtomicBool;

fn main() -> Result<()> {
    let device = devices()?.into_iter().next().context("Нет устройств OpenVINO")?;
    let backend = OpenVino { directory: directory(), device: device.id };
    let model = backend.models()?.into_iter()
        .find(|m| m.id == "ctc" && m.batch_contexts.contains(&0))
        .context("Нужна CTC-модель с полным контекстом")?;
    let job = Job {
        source: Source::File("recording.wav".into()), model, context: 0,
        streaming: false, output: "transcript.json".into(),
    };
    run(&backend, &backend.device, job, &AtomicBool::new(false), |text, seconds| {
        println!("{seconds:.1} с — {}", text.e2e);
    })?;
    Ok(())
}
```
