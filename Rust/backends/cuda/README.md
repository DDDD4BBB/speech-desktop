# CUDA для Speech Desktop

Нативный процесс на C++ использует CUDA Runtime (cudart), TensorRT 10 (nvinfer)
и nvonnxparser. Python и ONNX Runtime этому бэкенду не нужны.
Для каждого графа создаётся отдельный процесс и собирается движок на выбранной GPU.
Дискового кеша нет. Сборка может занять несколько минут и потребовать много видеопамяти.
Входы должны иметь фиксированный размер, поддерживаются линейные FP32 и INT64.
TF32 отключён. При ошибке TensorRT задание останавливается без переключения на CPU.

## Windows x64

Установите совместимые CUDA Toolkit и TensorRT 10.x SDK (ZIP), драйвер NVIDIA и
Visual Studio с инструментами C++. В Developer PowerShell x64 из каталога Rust
укажите фактический путь к SDK. Каталоги с DLL должны быть в PATH при запуске приложения.

~~~powershell
$trt = 'C:\SDK\TensorRT-10.x'
$env:PATH = "$trt\bin;$trt\lib;$env:CUDA_PATH\bin;$env:PATH"
.\backends\cuda\build.ps1 -TensorRT $trt
.\backends\cuda\runtime\speech-cuda.exe --devices
cargo run -p speech-desktop
~~~

Выберите CUDA и GPU в интерфейсе. Для поставки положите speech-cuda.exe в
backends/cuda/runtime. Пакеты моделей читаются из backends/cuda/models.
Если каталога нет, используются ONNX-файлы из backends/rocm/models.
Для его подготовки [экспортируйте графы Vulkan](../../../README.md#подготовка-vulkan)
и выполните `python Python/tools/rocm/prepare_models.py` из корня проекта.
Библиотеки AMD для выполнения CUDA-задания не нужны.

## Проверка

~~~powershell
cargo test -p speech-cuda
cargo test -p speech-desktop --test parity cuda_middle_wav -- --ignored --nocapture
~~~

Вторая команда требует GPU, нативный процесс, модели и эталонную запись проекта.
