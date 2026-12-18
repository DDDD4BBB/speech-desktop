# speech-rocm

Компилирует и исполняет ONNX-графы через C API AMD MIGraphX. Выбор GPU производится через HIP по идентификатору `ROCm.<индекс>`. Для пакетных контекстов 160, 320 и 640 мс подготовьте `encoder_*.native.onnx` командой `python Python/tools/rocm/prepare_models.py`. Для потока используется `step.onnx`. Первое открытие графа компилирует его и сохраняет в `runtime/cache/native`. При следующем открытии MIGraphX загружает скомпилированный граф. В ключ входят файл модели, GPU и версии файлов рантайма и драйвера. Повреждённая запись пересоздаётся. `SPEECH_ROCM_GRAPH_CACHE` меняет каталог, `SPEECH_ROCM_CACHE_TRACE=1` включает сообщения о сохранении и загрузке.

Передайте в `directory` каталог бэкенда с подпапкой `models/`. Для вызовов `models`, `batch` и `stream` импортируйте трейт `speech_api::Backend`.

```no_run
use speech_rocm::{devices, Rocm};
use speech_api::Backend;
use std::path::PathBuf;

let directory = PathBuf::from("backends/rocm");
let Some(device) = devices(&directory)?.into_iter().next() else { return Ok(()) };
let backend = Rocm { directory, device: device.id };
for model in backend.models()? {
    println!("{} {:?}", model.id, model.batch_contexts);
}
# Ok::<(), anyhow::Error>(())
```
