# CUDA для Speech Desktop

`speech-desktop` загружает `speech_cuda_adapter.dll` при использовании CUDA.
C++-адаптер предоставляет C ABI для загрузки готовых движков TensorRT 10
и их выполнения через CUDA Runtime в процессе приложения.
Пакеты лежат в `backends/cuda/devices/<UUID GPU>/models/`.
В пакет входят движки `.engine`, файлы порядка тензоров `.ports` и метаданные модели.
Если движок не удаётся загрузить, задание останавливается с ошибкой TensorRT.

Для готовой сборки Windows x64 используйте [инструкцию по подготовке движков](../../../docs/setup.md#подготовка-cuda).

## Сборка и подготовка моделей на Windows x64

Установите драйвер NVIDIA, совместимые CUDA Toolkit и TensorRT 10.x SDK (ZIP), а также
Visual Studio с инструментами C++. В Developer PowerShell x64 из каталога `Rust`
укажите фактический путь к SDK.

~~~powershell
$trt = 'C:\SDK\TensorRT-10.x'
$env:PATH = "$trt\bin;$trt\lib;$env:CUDA_PATH\bin;$env:PATH"
.\backends\cuda\build.ps1 -TensorRT $trt -PreparationTools
python ..\Python\tools\cuda\prepare_models.py --devices
~~~

Команда показывает индексы GPU в формате `CUDA.0`, `CUDA.1` и далее.
Подготовьте [графы ONNX](../../../docs/setup.md#подготовка-vulkan) и из каталога `Rust` выполните:

~~~powershell
python ..\Python\tools\cuda\prepare_models.py --device 0
cargo run -p speech-desktop
~~~

В пакете из релиза скрипт берёт графы из `backends/cuda/onnx`. При сборке из исходников он использует экспортированные модели из `Rust/backends/vulkan/models`, если каталога CUDA с ONNX-графами нет.
Параметр `--source` задаёт другой каталог экспорта, а `--variants ctc rnnt ssl` позволяет
выбрать нужные варианты. Сборка движков может занять несколько минут и потребовать
много видеопамяти. TF32 отключён. Повторите подготовку для каждой используемой GPU
и после смены версии TensorRT. Перед обновлением пакета закройте приложение.

В приложении выберите **CUDA** и GPU, для которой подготовлены движки. Для поставки
нужны `speech_cuda_adapter.dll` в `backends/cuda/runtime/`, подготовленные пакеты в `devices/`
и библиотеки CUDA Runtime и TensorRT, которые параметр `-BundleRuntime` добавляет
в `backends/cuda/runtime/` при сборке. Исходные ONNX-файлы,
`nvonnxparser` и `speech-cuda-prepare.exe` используются только при подготовке.
Для сборки одной DLL опустите `-PreparationTools`. Ранее подготовленные пакеты
`.engine` и `.ports` совместимы с адаптером при использовании той же GPU и версии TensorRT.

## Проверка

~~~powershell
cargo test -p speech-cuda
cargo test -p speech-desktop --test parity cuda_middle_wav -- --ignored --nocapture
~~~

Вторая команда требует GPU, готовые движки и эталонную запись проекта.
