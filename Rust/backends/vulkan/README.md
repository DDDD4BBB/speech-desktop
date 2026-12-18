# speech-vulkan

Vulkan — тестовый бэкенд. Его текущая производительность пока не удовлетворяет требованиям проекта.

Исполняет ONNX через ONNX Runtime, WebGPU и Vulkan-драйвер. `devices` проверяет индексы адаптеров Dawn. Для отображения названий в UI используйте `named_devices` с путём к исполняемому файлу, который обрабатывает `PROBE_ARG`. Идентификатор `Vulkan.<индекс>` фиксирует выбор устройства.

Передайте в `directory` каталог бэкенда с подпапкой `models/`. Для вызовов `models`, `batch` и `stream` импортируйте трейт `speech_api::Backend`.

```no_run
use speech_vulkan::{devices, Vulkan};
use speech_api::Backend;
use std::path::PathBuf;

let directory = PathBuf::from("backends/vulkan");
let Some(device) = devices(&directory)?.into_iter().next() else { return Ok(()) };
let backend = Vulkan { directory, device: device.id };
for model in backend.models()? {
    println!("{} {:?}", model.id, model.batch_contexts);
}
# Ok::<(), anyhow::Error>(())
```
