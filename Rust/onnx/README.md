# speech-onnx

Связывает Vulkan с ONNX Runtime. В процессе используется один хост ORT. `environment` регистрирует внешний execution provider при первом обращении. Корнем служит каталог бэкенда Vulkan.

Адаптер настраивает `SessionBuilder`, включая запись назначений операторов (`session.record_ep_graph_assignment_info`), и передаёт его в `Graph::load`. Входы должны называться `input_0`, `input_1` и далее и иметь фиксированные размеры и тип `f32` или `i64`. Для энкодера и потокового шага проверяется назначение хотя бы части вычислений выбранному провайдеру. Фактические назначения доступны через трейт `speech_acoustic::Graph`.

## Загрузка графа в адаптере

Передайте билдер с уже выбранным устройством и включите сбор сведений о назначении операторов. После загрузки трейт `Graph` даёт доступ к списку устройств до первого вызова `infer`.

```rust
use std::path::Path;
use ort::session::builder::SessionBuilder;
use speech_acoustic::Graph as _;
use speech_onnx::Graph;

fn load_encoder(builder: SessionBuilder, path: &Path, provider: &str, device: &str)
    -> anyhow::Result<Graph>
{
    let builder = builder.with_config_entry("session.record_ep_graph_assignment_info", "1")
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    let graph = Graph::load(builder, path, provider, device)?;
    println!("Устройства энкодера: {:?}", graph.devices());
    Ok(graph)
}
```
