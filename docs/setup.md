# Зависимости и подготовка моделей

## Установка готовой сборки Windows x64

1. Скачайте `speech-desktop-v0.1.2-windows-x64.zip` и распакуйте в отдельную папку. ZIP включает библиотеки Microsoft Visual C++ для приложения. [Релиз v0.1.2](https://github.com/DDDD4BBB/speech-desktop/releases/tag/v0.1.2)
2. Скачайте все тома выбранного бэкенда из таблицы. Положите тома одной серии рядом и откройте `.7z.001` в [7-Zip](https://www.7-zip.org/). Распакуйте содержимое прямо в папку с `speech-desktop.exe`. В ней появится каталог `backends/`. При необходимости повторите для других бэкендов.
3. Для CUDA сначала [подготовьте движки](#подготовка-cuda). Запустите `speech-desktop.exe` и выберите бэкенд, устройство и модель.

| Бэкенд | Тома | Модели |
|---|---:|---|
| OpenVINO | 7 | CTC, RNN-T, RNN-T INT8, SSL |
| Vulkan | 6 | CTC, RNN-T, SSL |
| ROCm для Radeon 780M (`gfx1103`) | 11 | CTC, RNN-T, SSL |
| CUDA | 7 | Исходные графы CTC, RNN-T, SSL для TensorRT |

Установите драйвер для выбранного GPU. Для распознавания файлов и видео по ссылке нужен [FFmpeg](https://ffmpeg.org/download.html), доступный через `PATH`.

После клонирования для сборки из исходников установите зависимости выбранного бэкенда. Чтобы получить пакеты из исходных весов, [создайте Python-окружение и скачайте модели](python.md#создание-окружения-с-нуля). Команды подготовки из исходников ниже выполняются из корня проекта, если не указано иначе.

## Стороннее ПО

Распакуйте готовое приложение и выбранный архив бэкенда в одну папку. В архивах Windows x64, собранных по инструкции ниже, модели и библиотеки идут вместе в каталоге `backends/`. При запуске приложение проверяет библиотеки и устройства и показывает доступные бэкенды в настройках. Для распознавания файлов и видео по ссылке установите [FFmpeg](https://ffmpeg.org/download.html) и добавьте его в `PATH`. Для интерактивного входа в YouTube нужен Chrome, Edge или Chromium.

- **Сборка в Windows.** Rust и Cargo с MSVC toolchain, Visual Studio Build Tools с рабочей нагрузкой «Разработка классических приложений на C++» и Windows SDK.
- **Сборка в Linux.** Rust и Cargo, системный компилятор и линкер (например, пакет `build-essential` в Debian/Ubuntu), `pkg-config` и заголовки ALSA (`libasound2-dev`). Для окна приложения нужна графическая сессия X11 или Wayland.
- **Подготовка моделей и запуск Python-примеров.** Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/) для команд установки из документации и пакеты из `Python/requirements.txt`, включая PyTorch и OpenVINO. Для захвата с микрофона через Python на Linux нужна системная библиотека PortAudio (`libportaudio2` в Debian/Ubuntu). Готовое приложение с подготовленным пакетом запускается без Python и Cargo.

| Бэкенд | Для запуска | Для подготовки пакета |
|---|---|---|
| OpenVINO | Нативный OpenVINO Runtime с плагином CPU или GPU. Для Intel GPU нужен драйвер с поддержкой OpenCL. В Windows скрипт запуска добавляет в `PATH` DLL из Python-пакета OpenVINO при наличии окружения `pyenv`. В Linux библиотеки должны быть доступны системному загрузчику. | Python-окружение проекта и исходные веса. [Подготовка OpenVINO](#подготовка-openvino) |
| Vulkan | Драйвер с поддержкой Vulkan, загрузчик Vulkan (`vulkan-1.dll` в Windows, `libvulkan.so.1` в Linux), ONNX Runtime 1.31.1 и плагин WebGPU 0.6.0 с Dawn. Скрипт подготовки устанавливает нативный комплект. | Python-окружение проекта, пакет `onnx==1.23.2` и исходные веса. [Подготовка Vulkan](#подготовка-vulkan) |
| ROCm | Совместимый AMD GPU, драйвер, HIP Runtime и нативный MIGraphX с C API. Для Windows x64 описана сборка локального комплекта для Radeon 780M (`gfx1103`). | Python-окружение проекта, подготовленные ONNX-графы из каталога Vulkan и исходные веса той же ревизии. Для распаковки комплекта Windows нужен 7-Zip. [Подготовка ROCm](#подготовка-rocm) |
| CUDA | Совместимый NVIDIA GPU и драйвер, CUDA Runtime, TensorRT 10.x (`nvinfer`), `speech_cuda_adapter.dll` и готовые движки TensorRT. Инструкция рассчитана на Windows x64. | CUDA Toolkit, TensorRT 10.x SDK с `nvonnxparser`, инструменты C++ из Visual Studio и экспортированные графы модели. [Подготовка CUDA](#подготовка-cuda) |

### Системные зависимости и ручная установка при сборке из исходников

- **Windows x64.** Если архив приложения собран без библиотек MSVC рядом с exe, установите Microsoft Visual C++ Redistributable (x64).
- **Linux.** Для звука нужна ALSA (`libasound.so.2`). Для интерфейса нужны библиотеки выбранной графической сессии X11 или Wayland, XKB (`libxkbcommon.so.0`) и Fontconfig (`libfontconfig.so.1`). В Debian/Ubuntu это пакеты `libasound2` или `libasound2t64` в зависимости от версии системы, `libxkbcommon0` и `libfontconfig1`. Для Wayland используются `libwayland-client0` и `libwayland-cursor0`, для X11 — `libx11-6` и `libxcb1`.

| Бэкенд | Windows | Linux |
|---|---|---|
| OpenVINO | `openvino_c.dll`, `openvino.dll`, `openvino_ir_frontend.dll`, `tbb12.dll` и плагин устройства `openvino_intel_cpu_plugin.dll` или `openvino_intel_gpu_plugin.dll`. Для GPU также нужен `OpenCL.dll` из комплекта драйвера. Добавьте каталог полного OpenVINO Runtime в `PATH`. | `libopenvino_c.so`, `libopenvino.so`, `libopenvino_ir_frontend.so`, TBB и плагин `libopenvino_intel_cpu_plugin.so` или `libopenvino_intel_gpu_plugin.so`. Для GPU также нужны загрузчик OpenCL и драйвер Intel. Используйте окружение установленного OpenVINO Runtime. |
| Vulkan | `onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_webgpu.dll` и `vulkan-1.dll` в `backends/vulkan/runtime/`. | `libonnxruntime.so`, `libonnxruntime_providers_shared.so` и `libonnxruntime_providers_webgpu.so` в `backends/vulkan/runtime/`. Системный загрузчик Vulkan `libvulkan.so.1` доступен в пакете `libvulkan1` в Debian/Ubuntu. |
| ROCm | `migraphx_c.dll`, `migraphx_gpu.dll`, `amdhip64_7.dll`, `rocblas.dll` и остальные файлы подготовленного комплекта `backends/rocm/runtime/gfx1103/`. | `libmigraphx_c.so`, `libamdhip64.so` и их зависимости из установленного ROCm и MIGraphX. Для нестандартного каталога задайте `SPEECH_ROCM_LIB_DIR` и настройте `LD_LIBRARY_PATH`. |
| CUDA | `nvinfer_10.dll` и DLL CUDA Runtime (`cudart64_*.dll`) в `PATH`. Файл `speech_cuda_adapter.dll` должен лежать в `backends/cuda/runtime/`. | В проекте описана сборка адаптера CUDA для Windows x64. |

Названия в таблице помогут определить недостающую библиотеку по сообщению загрузчика. Устанавливайте нативные комплекты целиком, поскольку плагины могут загружать дополнительные библиотеки из того же комплекта.

#### Где скачать библиотеки

- **Windows.** [Скачать Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vc14/vc_redist.x64.exe). [Страница загрузок Microsoft](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/).
- **Linux.** Устанавливайте системные библиотеки через менеджер пакетов своего дистрибутива. Страницы пакетов Debian — [ALSA для Debian 12](https://packages.debian.org/bookworm/libasound2), [ALSA для Debian 13](https://packages.debian.org/trixie/libasound2t64), [XKB](https://packages.debian.org/trixie/libxkbcommon0), [Fontconfig](https://packages.debian.org/trixie/libfontconfig1), [Wayland Client](https://packages.debian.org/trixie/libwayland-client0), [Wayland Cursor](https://packages.debian.org/trixie/libwayland-cursor0), [X11](https://packages.debian.org/trixie/libx11-6) и [XCB](https://packages.debian.org/trixie/libxcb1).
- **OpenVINO.** [OpenVINO Runtime для Windows](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-windows.html), [OpenVINO Runtime для Linux](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-linux.html) и [установка драйвера Intel GPU и OpenCL](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-gpu.html).
- **Vulkan.** Скрипт из раздела [«Подготовка Vulkan»](#подготовка-vulkan) скачивает [ONNX Runtime 1.31.1](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.31.1) и [провайдер WebGPU 0.6.0 (.nupkg)](https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.ep.webgpu/0.6.0/microsoft.ml.onnxruntime.ep.webgpu.0.6.0.nupkg). Системный загрузчик Vulkan для Linux доступен в пакете [`libvulkan1`](https://packages.debian.org/stable/libvulkan1).
- **ROCm.** [Установка ROCm и MIGraphX на Linux](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/docs-2.19.0/install/install-migraphx.html). Для Windows используйте [релиз MIGraphX-Windows](https://github.com/lc700x/MIGraphX-Windows/releases/tag/v10.1.0a20260822) и команды из раздела [«Подготовка ROCm»](#подготовка-rocm).
- **CUDA.** [Архив версий CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) и [загрузка TensorRT 10.x](https://developer.nvidia.com/tensorrt/download/10x). Выбирайте версии CUDA и TensorRT по [таблице совместимости TensorRT 10.x](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/support-matrix.html).

## Сборка архивов Windows x64

После сборки исполняемых файлов и подготовки моделей создайте архивы из корня проекта. Подставьте тег выпуска. Укажите путь к 7-Zip через `--seven-zip`, если `7z` отсутствует в `PATH`.

~~~powershell
cargo build --locked --release --manifest-path Rust/Cargo.toml -p speech-desktop --bins
python Python/tools/package_windows.py app v0.1.2 Rust/target/packages
python Python/tools/package_windows.py openvino v0.1.2 Rust/target/packages --runtime pyenv/Lib/site-packages/openvino/libs --notice pyenv/Lib/site-packages/openvino-2026.5.0.dist-info/licenses/LICENSE
python Python/tools/package_windows.py vulkan v0.1.2 Rust/target/packages
python Python/tools/package_windows.py rocm v0.1.2 Rust/target/packages
~~~

Чтобы включить MSVC в архив приложения, передайте команде `app` параметр `--msvc` с путём к каталогу `x64/Microsoft.VC*.CRT` из `VC/Redist/MSVC/<версия>` вашей установки Visual Studio. [Документация Microsoft](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files)

Для CUDA соберите адаптер и утилиту подготовки с параметрами `-PreparationTools -BundleRuntime`. Подготовьте исходные ONNX-модели в `Rust/backends/cuda/onnx/`, затем запустите `package_windows.py cuda` с тегом, папкой вывода, распакованным [встраиваемым Python 3.12 x64](https://www.python.org/downloads/windows/) через `--python` и файлами лицензий поставщиков через `--notice`. У каждого переданного файла лицензии должно быть уникальное имя. Архивы больше 1900 МиБ разбиваются на части. Для распаковки поместите все части в одну папку и откройте файл `.7z.001`.

## Подготовка пакетов моделей

### Подготовка OpenVINO

После установки Python-зависимостей и скачивания контрольных точек выполните из корня проекта в активированном окружении:

```sh
python Python/tools/openvino/export_profiles.py --complete
python Python/tools/openvino/prepare_models.py
```

Экспорт работает на CPU. Скрипты создают пакетные и потоковые графы для CTC и RNN-T, пакетные графы для SSL и устанавливают их в `Rust/backends/openvino/models/`. В приложении выберите **OpenVINO**, устройство и модель.

### OpenVINO RNN-T INT8

Для готового пакета выберите **OpenVINO → CPU → rnnt-int8**. Если приложение уже открыто, переключите бэкенд и вернитесь к OpenVINO, чтобы обновить список. Пакет находится в `Rust/backends/openvino/models/rnnt-int8/`. Идентификатор в интерфейсе берётся из имени папки, а `cfg.model_name` внутри остаётся `rnnt` для выбора декодера.

#### Как воспроизвести квантизацию

1. Подготовьте исходный пакет `Rust/backends/openvino/models/rnnt/` со всеми восемью графами `encoder_*.xml`, тремя `stream_*ms/step.xml`, парными BIN и ресурсами декодера. Для экспорта нужны FFmpeg в PATH, NumPy и OpenVINO из `Python/requirements.txt`. Оставьте минимум 3 ГБ свободного места для нового пакета.
2. Выберите локальную речевую запись продолжительностью от 30 секунд. Для приведённой команды нужен файл с 90 секундами речи.
3. Из корня проекта выполните в PowerShell следующие команды. При наличии готовой папки `rnnt-int8` скрипт остановится. Параметр `--models` позволяет выбрать другой каталог с исходной папкой `rnnt`.

```powershell
$audio = 'путь/к/калибровочной-записи.wav'
.\pyenv\Scripts\python.exe Python/tools/openvino/quantize_rnnt.py --audio $audio --seconds 90
```

4. Скрипт преобразует звук в моно 16 кГц и вычисляет 64 логарифмических мел-признака. Для каждого графа он измеряет максимальные абсолютные значения входов линейных слоёв. В потоке состояние энкодера и фронтенда переносится между блоками. Веса MatMul с постоянной матрицей квантизуются симметрично по выходным каналам, активации — по тензору через FakeQuantize с 255 уровнями. Декодеры, потоковый фронтенд и интерфейсы кешей сохраняют исходную точность.
5. Дождитесь проверки всех 11 графов. Скрипт компилирует каждый на CPU и проверяет наличие операций INT8 в графе исполнения. После успешной проверки временный пакет перемещается в каталог моделей.
6. Запустите проверку через Rust. Тест сравнивает длины выходов и обе версии текста с исходной моделью. Для короткого и длинного профилей используются `data/middle.wav` и три повтора записи. Потоковая проверка охватывает 160, 320 и 640 мс. Порог теста — не более 20% словесных правок относительно исходного вывода для каждой версии текста. Это проверка регрессии на одном примере. Для оценки точности на других записях нужен размеченный набор.

```powershell
$env:PATH = "$PWD\pyenv\Lib\site-packages\openvino\libs;$env:PATH"
$env:SPEECH_TEST_DEVICE = 'CPU'
cargo test --locked --release --manifest-path Rust/Cargo.toml -p speech-desktop --test parity openvino_rnnt_int8_profiles -- --ignored --nocapture
```

### Подготовка Vulkan

Vulkan — тестовый бэкенд. Его текущая производительность пока не удовлетворяет требованиям проекта.

В Slint выберите **Vulkan** в списке «Бэкенд». CTC и RNN-T используют пакетные и потоковые ONNX-графы. SSL выдаёт признаки в пакетном режиме. Графы лежат в `Rust/backends/vulkan/models/<модель>/`, нативные библиотеки — в соседней папке `runtime/`. Нужен драйвер с поддержкой Vulkan. На Linux также требуется `libvulkan.so.1`.

Для подготовки пакета из локальных контрольных точек выполните команды из корня проекта в Python-окружении из раздела «Создание окружения с нуля». Полный набор графов занимает около 23 ГБ. Параметр `--variants ctc` ограничивает экспорт одной моделью.

```sh
python -m pip install onnx==1.23.2
python Python/tools/vulkan/prepare_runtime.py
python Python/tools/vulkan/prepare_models.py
cargo test --locked --manifest-path Rust/Cargo.toml --test parity vulkan_middle_wav -- --ignored
```

Скрипт подготовки проверяет SHA-256 двух архивов NuGet. В Windows запускайте его на целевом компьютере с установленным драйвером Vulkan, чтобы он скопировал системный загрузчик рядом с Dawn. При распознавании сеть и Python не требуются. Для записи профиля операторов укажите существующую папку в `SPEECH_VULKAN_PROFILE_DIR`. ONNX Runtime может выполнять отдельные операторы на CPU.

Для поставки пользователю соберите исполняемый файл отдельно для каждой ОС. Положите рядом каталог `backends/`. Для Windows можно использовать [скрипт упаковки](#сборка-архивов-windows-x64). В Linux сделайте установленный OpenVINO Runtime доступным через `LD_LIBRARY_PATH`. Для запуска с подготовленными моделями Cargo, Python, PyTorch и исходные контрольные точки не требуются. Зафиксированные версии Rust-зависимостей находятся в `Rust/Cargo.lock`.

В результате `seconds` означает длительность обработанного аудио. Поле `processing_seconds` измеряется монотонными часами от начала задания до сохранения отчёта и включает подготовку модели, чтение аудио и распознавание. При записи с микрофона сюда входит ожидание звука.

### Подготовка ROCm

В списке **Бэкенд** выберите **ROCm**, затем совместимый AMD GPU. Бэкенд загружает графы ONNX напрямую через C API MIGraphX. На Linux установите ROCm и MIGraphX и добавьте каталог их библиотек в путь загрузчика. Если библиотеки лежат вне системного пути, задайте `SPEECH_ROCM_LIB_DIR` для `libmigraphx_c.so` и `libamdhip64.so`, а для их зависимостей настройте `LD_LIBRARY_PATH`.

Для Radeon 780M (`gfx1103`) на Windows x64 используется локальный комплект MIGraphX. Скачайте `build.7z` из [релиза MIGraphX-Windows](https://github.com/lc700x/MIGraphX-Windows/releases/tag/v10.1.0a20260822). Установите библиотеки AMD в каталог проекта и передайте установщику путь к архиву. Для распаковки нужен 7-Zip.

```powershell
uv pip install --python pyenv/Scripts/python.exe --target Rust/backends/rocm/runtime/sdk --no-deps --index-url https://rocm.nightlies.amd.com/whl-multi-arch/ rocm-sdk-core==10.1.0a20260822 rocm-sdk-libraries==10.1.0a20260822 rocm-sdk-device-gfx1103==10.1.0a20260822
pyenv/Scripts/python.exe Python/tools/rocm/prepare_gfx1103.py build.7z Rust/backends/rocm/runtime/sdk --seven-zip "C:/Program Files/7-Zip/7z.exe"
pyenv/Scripts/python.exe Python/tools/rocm/prepare_models.py
```

Установщик сверяет SHA-256 архива и подготавливает `runtime/gfx1103`. Устройство перечисляется через HIP. Граф компилируется на выбранном GPU и сохраняется в `backends/rocm/runtime/cache/native`, откуда его можно загрузить после перезапуска. На Radeon 780M используются rocBLAS и кэш ядер MIOpen.

`prepare_models.py` устанавливает CTC, RNN-T и SSL в `backends/rocm/models/`. Он берёт общий пакет ONNX из каталога Vulkan и из локальных контрольных точек той же ревизии экспортирует `encoder_*.native.onnx` для пакетных контекстов 160, 320 и 640 мс. Повторите команду для обновления уже установленного пакета. Для работы приложения Python не требуется.

```sh
cargo test --locked --manifest-path Rust/Cargo.toml --test parity rocm_middle_wav -- --ignored
```

### Подготовка CUDA

Распакуйте приложение Windows x64 и все семь томов CUDA в одну папку. Установите совместимый драйвер NVIDIA. Откройте PowerShell в папке с `speech-desktop.exe` и соберите движки TensorRT на целевой GPU с помощью Python из комплекта. Библиотеки CUDA и TensorRT загружаются из архива, поэтому отдельная установка SDK и изменения `PATH` для CUDA не нужны.

~~~powershell
.\backends\cuda\python\python.exe .\Python\tools\cuda\prepare_models.py --devices
.\backends\cuda\python\python.exe .\Python\tools\cuda\prepare_models.py --device 0 --variants ctc
~~~

В `--device 0` подставьте индекс нужной GPU из списка. Для других моделей используйте `--variants rnnt ssl` или перечислите все нужные варианты. После завершения запустите приложение и выберите CUDA, устройство и модель. При смене GPU или версии TensorRT подготовьте движки заново. Для собственного набора моделей воспользуйтесь [инструкцией по сборке из исходников](../Rust/backends/cuda/README.md).

#### Установка CUDA из GitHub Release v0.1.1

1. Скачайте архивы `speech-desktop-v0.1.1-windows-x64.zip` и `backend-cuda-v0.1.1-windows-x64.7z` и распакуйте их в одну папку. [GitHub Release v0.1.1](https://github.com/DDDD4BBB/speech-desktop/releases/tag/v0.1.1)
2. Установите драйвер NVIDIA, [CUDA Toolkit 12.9](https://developer.nvidia.com/cuda-toolkit-archive), [Microsoft Visual C++ Redistributable x64](https://aka.ms/vc14/vc_redist.x64.exe) и [Python 3.12 x64](https://www.python.org/downloads/windows/). Распакуйте [TensorRT 10.13.2.6 для CUDA 12.9](https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.2/zip/TensorRT-10.13.2.6.Windows.win10.cuda-12.9.zip).
3. Откройте PowerShell в папке приложения, подставьте пути к CUDA и TensorRT и выполните команды. В `--device 0` подставьте индекс нужной GPU из списка.

~~~powershell
$trt = 'C:\SDK\TensorRT-10.13.2.6'
$cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'
$env:PATH = "$trt\lib;$trt\bin;$cuda\bin;$env:PATH"
py -3.12 .\Python\tools\cuda\prepare_models.py --devices
py -3.12 .\Python\tools\cuda\prepare_models.py --device 0 --variants ctc
.\speech-desktop.exe
~~~

Дождитесь завершения сборки перед запуском приложения. Скрипт проверяет загрузку движков и сохраняет их в `backends\cuda\devices\<UUID GPU>\models\ctc\`. В приложении выберите **CUDA**, нужное устройство и модель **ctc**. Доступны полный пакетный контекст и потоковый контекст 160 мс. При смене GPU или версии TensorRT повторите сборку. Подробности и пример для CLI есть в `README-CUDA.md` внутри архива.
