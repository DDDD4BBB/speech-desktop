# speech-workflow

Выполняет задание `Job` от чтения звука до записи отчёта. `run` синхронна. В графическом приложении вызывайте её в рабочем потоке. Аргумент `device` записывается в отчёт, а устройство для вычислений задаётся при создании самого бэкенда.

Пакетный режим принимает файл или ссылку на видео и объединяет результаты сегментов. Потоковый режим принимает файл, ссылку на видео или микрофон. Установка `stop` завершает поток с обработкой остатка и сохранением результата. В пакетном режиме отмена завершает задание ошибкой до сохранения отчёта.

`run` возвращает записанное значение JSON. Для SSL рядом с JSON создаётся `.npy` с формой `[channels, frames]`. Поле `seconds` измеряет длительность звука, `processing_seconds` — время обработки до сохранения. Обработчик прогресса получает текущий текст и длительность уже принятого звука в секундах.

```rust
use speech_api::{Backend, Model};
use speech_workflow::{run, Job, Source};
use std::sync::atomic::AtomicBool;

fn transcribe(backend: &dyn Backend, device: &str, model: Model) -> anyhow::Result<()> {
    let job = Job {
        source: Source::File("recording.wav".into()), model, context: 0,
        streaming: false, output: "transcript.json".into(),
    };
    run(backend, device, job, &AtomicBool::new(false), |text, seconds| {
        println!("{seconds:.1} с — {}", text.e2e);
    })?;
    Ok(())
}
```
