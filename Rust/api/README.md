# speech-api

Контракт между вызывающим кодом и бэкендом распознавания. `Backend::models` возвращает установленные пакеты и доступные для каждого контексты. Выберите контекст из списка нужного режима и откройте одну сессию на запись.

`Batch::segment` принимает цельный сегмент моно PCM `f32` с частотой `RATE` (16 кГц). Результат содержит две версии текста или матрицу признаков в порядке «канал, кадр». Для потока передавайте последовательные порции PCM в `Stream::push`, заменяйте отображаемую гипотезу целиком и вызовите `finish` при завершении.

```rust
use speech_api::{Output, Segment};

fn feature_shape(segment: &Segment) -> Option<(usize, usize)> {
    match &segment.output {
        Output::Features { channels, .. } => Some((*channels, segment.frames)),
        Output::Speech(_) => None,
    }
}
```
