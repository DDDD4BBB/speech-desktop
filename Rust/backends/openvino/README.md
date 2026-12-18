# speech-openvino

Исполняет пары OpenVINO IR (`.xml` и `.bin`). Требуются нативный OpenVINO Runtime и плагин выбранного устройства. При перечислении GPU библиотека пробует скомпилировать FP32 MatMul. Если ошибка выполнения содержит `CL_BUILD_PROGRAM_FAILURE`, вызывающий код может передать её в `record_build_failure`, чтобы исключить устройство из дальнейшего выбора в этом процессе.

Передайте в `directory` каталог бэкенда с подпапкой `models/`. Для вызовов `models`, `batch` и `stream` импортируйте трейт `speech_api::Backend`.

```no_run
use speech_openvino::{devices, OpenVino};
use speech_api::Backend;
use std::path::PathBuf;

let directory = PathBuf::from("backends/openvino");
let Some(device) = devices()?.into_iter().next() else { return Ok(()) };
let backend = OpenVino { directory, device: device.id };
for model in backend.models()? {
    println!("{} {:?}", model.id, model.batch_contexts);
}
# Ok::<(), anyhow::Error>(())
```
