# Speech Desktop

Локальное приложение для распознавания речи из файла или с микрофона на Windows и Linux. Интерфейс написан на Slint. Для GigaAM-v4 доступны OpenVINO, Vulkan, ROCm и CUDA с TensorRT. Инструкция по сборке CUDA-процесса рассчитана на Windows x64. Устройство проекта и размещение моделей описаны в [architecture.md](architecture.md).

По умолчанию интерфейс открывается на английском. Чтобы переключиться на русский, откройте **Settings → Language → Русский**. Выбор сохраняется между запусками. В инструкциях ниже названия элементов приведены для русского интерфейса.

## Структура проекта

| Каталог | Содержимое |
|---|---|
| `Python/` | Пакетная и потоковая реализации, бенчмарк и зависимости. Исходные модели лежат в `Python/models/`, экспортированные графы — в `Python/ir/`. |
| `Python/tools/` | Подготовка пакетов моделей и нативных библиотек для Rust-бэкендов. |
| `Rust/` | Приложение Slint, библиотеки и тесты. Установленные пакеты лежат в `Rust/backends/<бэкенд>/`. |

После клонирования выберите бэкенд и установите его зависимости. Чтобы получить пакеты из исходных весов, [создайте Python-окружение и скачайте модели](#создание-окружения-с-нуля). Веса, экспортированные графы, нативные пакеты, тестовые записи и результаты хранятся локально.

Команды ниже выполняются из корня проекта.

## Стороннее ПО

Для запуска готового приложения нужен пакет моделей в каталоге `backends/` и библиотеки выбранного бэкенда. Для распознавания файлов и видео по ссылке установите [FFmpeg](https://ffmpeg.org/download.html) и добавьте его в `PATH`. Для интерактивного входа в YouTube нужен Chrome, Edge или Chromium.

- **Сборка в Windows.** Rust и Cargo с MSVC toolchain, Visual Studio Build Tools с рабочей нагрузкой «Разработка классических приложений на C++» и Windows SDK.
- **Сборка в Linux.** Rust и Cargo, системный компилятор и линкер (например, пакет `build-essential` в Debian/Ubuntu), `pkg-config` и заголовки ALSA (`libasound2-dev`). Для окна приложения нужна графическая сессия X11 или Wayland.
- **Подготовка моделей и запуск Python-примеров.** Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/) для команд установки из README и пакеты из `Python/requirements.txt`, включая PyTorch и OpenVINO. Для захвата с микрофона через Python на Linux нужна системная библиотека PortAudio (`libportaudio2` в Debian/Ubuntu). Готовое приложение с подготовленным пакетом запускается без Python и Cargo.

| Бэкенд | Для запуска | Для подготовки пакета |
|---|---|---|
| OpenVINO | Нативный OpenVINO Runtime с плагином CPU или GPU. Для Intel GPU нужен драйвер с поддержкой OpenCL. В Windows скрипт запуска добавляет в `PATH` DLL из Python-пакета OpenVINO при наличии окружения `pyenv`. В Linux библиотеки должны быть доступны системному загрузчику. | Python-окружение проекта и исходные веса. [Подготовка OpenVINO](#подготовка-openvino) |
| Vulkan | Драйвер с поддержкой Vulkan, загрузчик Vulkan (`vulkan-1.dll` в Windows, `libvulkan.so.1` в Linux), ONNX Runtime 1.31.1 и плагин WebGPU 0.6.0 с Dawn. Скрипт подготовки устанавливает нативный комплект. | Python-окружение проекта, пакет `onnx==1.23.2` и исходные веса. [Подготовка Vulkan](#подготовка-vulkan) |
| ROCm | Совместимый AMD GPU, драйвер, HIP Runtime и нативный MIGraphX с C API. Для Windows x64 описана сборка локального комплекта для Radeon 780M (`gfx1103`). | Python-окружение проекта, подготовленные ONNX-графы из каталога Vulkan и исходные веса той же ревизии. Для распаковки комплекта Windows нужен 7-Zip. [Подготовка ROCm](#подготовка-rocm) |
| CUDA | Совместимый NVIDIA GPU и драйвер, CUDA Runtime, библиотеки TensorRT 10.x (`nvinfer`, `nvonnxparser`) и собранный процесс `speech-cuda.exe`. Инструкция рассчитана на Windows x64. | CUDA Toolkit, TensorRT 10.x SDK и инструменты C++ из Visual Studio. Для получения ONNX-графов используется подготовка моделей Vulkan и ROCm. [Подготовка CUDA](#подготовка-cuda) |

### Библиотеки для запуска готовой сборки

- **Windows x64.** Установите Microsoft Visual C++ Redistributable (x64). Он предоставляет `VCRUNTIME140.dll` для `speech-desktop.exe` и библиотеки MSVC, которые используют нативные бэкенды.
- **Linux.** Для звука нужна ALSA (`libasound.so.2`). Для интерфейса нужны библиотеки выбранной графической сессии X11 или Wayland, XKB (`libxkbcommon.so.0`) и Fontconfig (`libfontconfig.so.1`). В Debian/Ubuntu это пакеты `libasound2` или `libasound2t64` в зависимости от версии системы, `libxkbcommon0` и `libfontconfig1`. Для Wayland используются `libwayland-client0` и `libwayland-cursor0`, для X11 — `libx11-6` и `libxcb1`.

| Бэкенд | Windows | Linux |
|---|---|---|
| OpenVINO | `openvino_c.dll`, `openvino.dll`, `openvino_ir_frontend.dll`, `tbb12.dll` и плагин устройства `openvino_intel_cpu_plugin.dll` или `openvino_intel_gpu_plugin.dll`. Для GPU также нужен `OpenCL.dll` из комплекта драйвера. Добавьте каталог полного OpenVINO Runtime в `PATH`. | `libopenvino_c.so`, `libopenvino.so`, `libopenvino_ir_frontend.so`, TBB и плагин `libopenvino_intel_cpu_plugin.so` или `libopenvino_intel_gpu_plugin.so`. Для GPU также нужны загрузчик OpenCL и драйвер Intel. Используйте окружение установленного OpenVINO Runtime. |
| Vulkan | `onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_webgpu.dll` и `vulkan-1.dll` в `backends/vulkan/runtime/`. | `libonnxruntime.so`, `libonnxruntime_providers_shared.so` и `libonnxruntime_providers_webgpu.so` в `backends/vulkan/runtime/`. Системный загрузчик Vulkan `libvulkan.so.1` доступен в пакете `libvulkan1` в Debian/Ubuntu. |
| ROCm | `migraphx_c.dll`, `migraphx_gpu.dll`, `amdhip64_7.dll`, `rocblas.dll` и остальные файлы подготовленного комплекта `backends/rocm/runtime/gfx1103/`. | `libmigraphx_c.so`, `libamdhip64.so` и их зависимости из установленного ROCm и MIGraphX. Для нестандартного каталога задайте `SPEECH_ROCM_LIB_DIR` и настройте `LD_LIBRARY_PATH`. |
| CUDA | `nvinfer_10.dll`, `nvonnxparser_10.dll` и DLL CUDA Runtime (`cudart64_*.dll`) в `PATH`. Файл `speech-cuda.exe` должен лежать в `backends/cuda/runtime/`. | В проекте описана сборка процесса CUDA для Windows x64. |

Названия в таблице помогут определить недостающую библиотеку по сообщению загрузчика. Устанавливайте нативные комплекты целиком, поскольку плагины могут загружать дополнительные библиотеки из того же комплекта.

#### Где скачать библиотеки

- **Windows.** [Скачать Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vc14/vc_redist.x64.exe). [Страница загрузок Microsoft](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/).
- **Linux.** Устанавливайте системные библиотеки через менеджер пакетов своего дистрибутива. Страницы пакетов Debian — [ALSA для Debian 12](https://packages.debian.org/bookworm/libasound2), [ALSA для Debian 13](https://packages.debian.org/trixie/libasound2t64), [XKB](https://packages.debian.org/trixie/libxkbcommon0), [Fontconfig](https://packages.debian.org/trixie/libfontconfig1), [Wayland Client](https://packages.debian.org/trixie/libwayland-client0), [Wayland Cursor](https://packages.debian.org/trixie/libwayland-cursor0), [X11](https://packages.debian.org/trixie/libx11-6) и [XCB](https://packages.debian.org/trixie/libxcb1).
- **OpenVINO.** [OpenVINO Runtime для Windows](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-windows.html), [OpenVINO Runtime для Linux](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-linux.html) и [установка драйвера Intel GPU и OpenCL](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-gpu.html).
- **Vulkan.** Скрипт из раздела [«Подготовка Vulkan»](#подготовка-vulkan) скачивает [ONNX Runtime 1.31.1](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.31.1) и [провайдер WebGPU 0.6.0 (.nupkg)](https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.ep.webgpu/0.6.0/microsoft.ml.onnxruntime.ep.webgpu.0.6.0.nupkg). Системный загрузчик Vulkan для Linux доступен в пакете [`libvulkan1`](https://packages.debian.org/stable/libvulkan1).
- **ROCm.** [Установка ROCm и MIGraphX на Linux](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/docs-2.19.0/install/install-migraphx.html). Для Windows используйте [релиз MIGraphX-Windows](https://github.com/lc700x/MIGraphX-Windows/releases/tag/v10.1.0a20260822) и команды из раздела [«Подготовка ROCm»](#подготовка-rocm).
- **CUDA.** [Архив версий CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) и [загрузка TensorRT 10.x](https://developer.nvidia.com/tensorrt/download/10x). Выбирайте версии CUDA и TensorRT по [таблице совместимости TensorRT 10.x](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/support-matrix.html).

## Документация Rust-библиотек

Для запуска распознавания из Rust начните с `speech-workflow` и адаптера нужного устройства. Для добавления вычислительного бэкенда используйте контракты `speech-api` и `speech-acoustic`.

| Библиотека | Что описано |
|---|---|
| [`speech-api`](Rust/api/README.md) | Контракты моделей, сессий и результатов |
| [`speech-audio`](Rust/audio/README.md) | Файл, микрофон и разбиение PCM |
| [`speech-workflow`](Rust/workflow/README.md) | Задание, остановка, прогресс и отчёт JSON/NPY |
| [`speech-acoustic`](Rust/acoustic/README.md) | Подготовка признаков, декодирование и интерфейс графа |
| [`speech-onnx`](Rust/onnx/README.md) | Общий хост ONNX Runtime и тензоры |
| [`speech-openvino`](Rust/backends/openvino/README.md) | Графы IR и выбор устройства OpenVINO |
| [`speech-vulkan`](Rust/backends/vulkan/README.md) | Адаптеры Dawn и выполнение ONNX на Vulkan |
| [`speech-rocm`](Rust/backends/rocm/README.md) | HIP-устройства и нативный C API MIGraphX |
| [`speech-cuda`](Rust/backends/cuda/README.md) | CUDA Runtime и TensorRT в отдельном процессе |
| [`speech-desktop`](Rust/desktop/README.md) | Поиск пакетов и запуск задания из приложения |

Из корня проекта соберите справочник по публичному API и проверьте примеры:

```sh
cargo doc --locked --manifest-path Rust/Cargo.toml --workspace --lib --no-deps
cargo test --locked --manifest-path Rust/Cargo.toml --workspace --doc
```

Откройте `Rust/target/doc/speech_desktop/index.html`. На странице библиотеки приложения есть пример распознавания файла с выбором модели из локального каталога.

## Запуск приложения

**Windows.** После подготовки выбранного бэкенда запустите `Rust/start-windows.cmd`. Скрипт запускает готовый исполняемый файл или собирает приложение через Cargo и добавляет DLL OpenVINO из `pyenv` в путь загрузчика. Для сборки из исходников нужны Rust с MSVC toolchain и Visual Studio Build Tools. Для распознавания файлов нужен `ffmpeg.exe` в `PATH`. Перетащите файл в окно, выберите модель, режим, контекст и путь результата. Кнопка «Начать» создаёт новую сессию. Сначала выберите «Бэкенд», затем «Устройство». OpenVINO показывает идентификатор и название устройства, Vulkan — индекс адаптера Dawn и название карты, которую открыл драйвер. Если загрузчик не сообщает название, остаётся индекс. Перед заполнением списка OpenVINO проверяет компиляцию FP32 MatMul на каждом GPU. При ошибке `CL_BUILD_PROGRAM_FAILURE` во время проверки или задания устройство исключается из списка OpenVINO до перезапуска приложения. Приложение запоминает выбор для каждого бэкенда до закрытия окна.

**Linux.** Нужны компилятор Rust, системный линкер, `pkg-config`, заголовки ALSA (в Debian/Ubuntu пакет `libasound2-dev`), FFmpeg, графическая сессия X11 или Wayland. Для бэкенда OpenVINO установите OpenVINO Runtime с выбранным CPU/GPU-плагином. Для OpenVINO на Intel GPU нужен также драйвер вычислений. Для Vulkan подготовьте пакет по инструкции ниже. При установке OpenVINO из архива загрузите окружение его скриптом `setupvars.sh`. С подготовленным каталогом моделей выполните из корня проекта:

```sh
cargo run --release --locked --manifest-path Rust/Cargo.toml -p speech-desktop
```

В разделе **Настройки** выберите бэкенд, модель, устройство, путь к файлу результата JSON и тему оформления. При запуске используется тема системы. Кнопка **Готово** возвращает к распознаванию. Для каждого из двух результатов есть отдельная кнопка **Копировать**.

Переключатель **Пакетный / Потоковый** задаёт режим обработки. В потоковом режиме доступны микрофон и, в Windows, звук компьютера. Для моделей без потоковых графов доступен пакетный режим.

Кнопка **Загрузить модель** держит в памяти графы выбранной модели для текущих бэкенда, устройства, режима и контекста. Кнопка **Выгрузить модель** освобождает сессию. В настройках можно выбрать выгрузку через 1, 5, 15 или 30 минут простоя либо отключить таймер. По умолчанию модель выгружается через 5 минут после загрузки или завершения задания. При смене параметров модели текущая сессия освобождается. Если нажать **Начать** без предварительной загрузки, приложение создаст сессию для одного задания и освободит её по его завершении.

### Распознавание по ссылке

Снимите флажок «Микрофон», вставьте HTTP(S)-ссылку в поле «Аудиофайл или ссылка на видео», выберите модель и нажмите «Начать». Встроенная библиотека Telluride получает аудио из YouTube и других поддерживаемых сайтов. Из плейлиста обрабатывается первая запись. Для декодирования нужен FFmpeg в PATH. Для YouTube встроен QuickJS.

Для загрузки через файл откройте **Настройки → Cookies YouTube** и перетащите туда `cookies.txt` в формате Netscape. Можно также ввести путь и нажать **Подключить**. Приложение запоминает путь и читает файл при каждой загрузке. Если YouTube отклонит cookies, подключите свежий файл. Кнопка **Убрать** удаляет сохранённый путь. Если задана переменная `SPEECH_YOUTUBE_COOKIES`, она используется при отсутствии сохранённого пути.

Если файл cookies не подключён и YouTube запрашивает вход, сообщает о недоступности ролика или возвращает HTTP 403 при загрузке дорожки, приложение открывает отдельное окно Chrome, Edge или Chromium. Войдите в Google в обычном окне отдельного профиля. Когда на YouTube появится значок вашего аккаунта, закройте это окно. На вход отводится 10 минут. Приложение повторно откроет профиль для получения данных плеера и продолжит загрузку. Для роликов с ограничениями доступа потребуется аккаунт с правом просмотра.

Приложение проверяет браузер по умолчанию для HTTPS в Windows и Linux. Если это Chrome, Edge или Chromium и браузер доступен, приложение выбирает его. Иначе используется первый найденный поддерживаемый браузер. Для каждого браузера выделен отдельный профиль в каталоге `speech-desktop` внутри `%LOCALAPPDATA%` в Windows или `$XDG_DATA_HOME` в Linux (обычно `~/.local/share`). При смене браузера может потребоваться повторный вход. При следующем запуске используется тот же профиль.

В Windows можно распознавать ролик во время воспроизведения в браузере. Выберите модель с потоковым режимом, выберите **Потоковый** и включите **Звук компьютера**, нажмите **Начать** и запустите ролик. Когда он закончится, нажмите **Завершить и сохранить**. Захватывается весь звук устройства воспроизведения по умолчанию. При необходимости войдите в YouTube в самом браузере. Для прямой обработки ссылки используйте Ctrl+V в поле ссылки.

Сначала приложение загружает дорожку во временную папку, затем распознаёт её в выбранном режиме. Потоковый режим показывает текст по мере обработки загруженной записи. По завершении или отмене временные файлы удаляются. В JSON сохраняется исходная ссылка.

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

В Slint выберите **Vulkan** в списке «Бэкенд». CTC и RNN-T используют пакетные и потоковые ONNX-графы. SSL выдаёт признаки в пакетном режиме. Графы лежат в `Rust/backends/vulkan/models/<модель>/`, нативные библиотеки — в соседней папке `runtime/`. Нужен драйвер с поддержкой Vulkan. На Linux также требуется `libvulkan.so.1`.

Для подготовки пакета из локальных контрольных точек выполните команды из корня проекта в Python-окружении из раздела «Создание окружения с нуля». Полный набор графов занимает около 23 ГБ. Параметр `--variants ctc` ограничивает экспорт одной моделью.

```sh
python -m pip install onnx==1.23.2
python Python/tools/vulkan/prepare_runtime.py
python Python/tools/vulkan/prepare_models.py
cargo test --locked --manifest-path Rust/Cargo.toml --test parity vulkan_middle_wav -- --ignored
```

Скрипт подготовки проверяет SHA-256 двух архивов NuGet. В Windows запускайте его на целевом компьютере с установленным драйвером Vulkan, чтобы он скопировал системный загрузчик рядом с Dawn. При распознавании сеть и Python не требуются. Для записи профиля операторов укажите существующую папку в `SPEECH_VULKAN_PROFILE_DIR`. ONNX Runtime может выполнять отдельные операторы на CPU.

Для поставки пользователю соберите исполняемый файл отдельно для каждой ОС. Положите рядом каталог `backends/`. Для бэкенда OpenVINO сделайте его библиотеки доступными загрузчику через `PATH` в Windows или `LD_LIBRARY_PATH` в Linux. При таком запуске Cargo, Python, PyTorch и исходные контрольные точки не требуются. Зафиксированные версии Rust-зависимостей находятся в `Rust/Cargo.lock`.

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

Соберите нативный процесс и подготовьте ONNX-пакет по [инструкции для CUDA](Rust/backends/cuda/README.md). В приложении выберите **CUDA** и устройство NVIDIA.

## Тесты Rust

Из корня проекта выполните:

```sh
cargo test --locked --manifest-path Rust/Cargo.toml -p speech-workflow -p speech-audio
```

Эти тесты используют синтетический PCM и временные файлы. Полная проверка с Intel GPU, локальными моделями, FFmpeg и эталонными результатами Python описана в [разделе «Проверка»](architecture.md#проверка).

## Примеры Python для GigaAM-v4


Из папки проекта в PowerShell запустите нужный пример. Каждый берёт `data/middle.wav`, выводит результат в консоль и записывает его в `data/results`.

```powershell
.\pyenv\Scripts\python.exe Python/example.py rnnt
.\pyenv\Scripts\python.exe Python/example.py ctc
.\pyenv\Scripts\python.exe Python/example.py ssl
```

RNN-T и CTC возвращают два текста. В `raw` записаны распознанные слова, в `e2e` модель сама расставляет знаки препинания и выбирает регистр. SSL сохраняет признаки в `data/results/ssl.npy`. Оси массива — каналы признаков и время.

На Intel Arc B580 (`GPU.0`, OpenVINO 2026.5.0) обе ASR-модели в полном контексте выдали один и тот же результат `e2e`:

> То рыночная ипотека станет недоступной практически. Поэтому, если мы хотим, чтобы ипотека была доступна

Оба выхода каждой модели посимвольно совпали с PyTorch на CPU. SSL вернула массив `float32` размером 768 × 200 с косинусным сходством 0,99999988 относительно PyTorch.

## Тестовая запись

### Потоковое распознавание

`Python/streaming.py` принимает файл или сигнал с микрофона. Он выводит новые фрагменты текста сразу, сохраняет состояние энкодера и декодера между пакетами и вызывает `flush()` в конце. Поддерживаются RNN-T и CTC. При первом запуске для выбранной модели и контекста скрипт готовит потоковые графы OpenVINO до открытия микрофона.

```powershell
.\pyenv\Scripts\python.exe Python/streaming.py rnnt -i mic -o .\микрофон.json
.\pyenv\Scripts\python.exe Python/streaming.py --list-mics
.\pyenv\Scripts\python.exe Python/streaming.py ctc --mic --mic-device 1 --context 320
.\pyenv\Scripts\python.exe Python/streaming.py rnnt -i ".\data\middle.wav" -o .\поток.json
```

Для остановки микрофона нажмите **Ctrl+C**. С параметром `-o` скрипт сохранит итоговые `raw` и `e2e` в JSON. По умолчанию используется микрофон Windows и контекст 160 мс. Для другого устройства подставьте индекс из `--list-mics`; выбранное устройство должно поддерживать моно 16 кГц. Доступные значения `--context` — 160, 320 и 640 мс.

### Подготовка тестового фрагмента

Для Python-примеров и аппаратных тестов подготовьте `data/middle.wav`: восемь секунд речи в моно PCM 16 кГц. Подставьте путь к своей записи. Для воспроизведения приведённых в README исторических результатов нужен фрагмент **39:11,996–39:19,996** пресс-конференции Банка России от 23 октября 2026 года.

```powershell
New-Item -ItemType Directory -Force data | Out-Null
$source = 'путь/к/речевой-записи.wav'
ffmpeg -y -i $source -t 8 -ac 1 -ar 16000 -c:a pcm_s16le ./data/middle.wav
```

Входной файл можно задать через `-i`, `--input` или `--audio`. Можно передать целый MP3 или WAV. При необходимости скрипт вызывает `ffmpeg` из PATH и преобразует звук во временный монофайл 16 кГц. Минимальная длительность записи — 20 мс.

Записи длиннее 30 секунд обрабатываются последовательно. Скрипт выбирает тихий участок для разреза между 25-й и 30-й секундой каждого блока. В JSON сохраняются общий текст и массив `segments` с границами в секундах; у CTC и RNN-T каждый сегмент содержит поля `raw` и `e2e`.

Через `-o` или `--output` передайте путь к файлу `.json` или папке результатов. Скрипт создаёт недостающие папки. Для SSL рядом с JSON сохраняется массив с тем же именем и расширением `.npy`.

```powershell
.\pyenv\Scripts\python.exe Python/example.py rnnt -i ".\data\middle.wav" -o ".\data\results\ипотека.json"
```

## Вычисления

При первом запуске скрипт переводит официальные веса в OpenVINO IR и сохраняет XML/BIN в `Python/ir`. Энкодер специализируется под число входных спектральных кадров и выбранный контекст. Повторный запуск с такими же параметрами использует готовый IR. Скрипт компилирует энкодер и обученные головы для устройства `GPU` и проверяет `EXECUTION_DEVICES`. Подготовку мел-спектрограммы, управление циклом декодирования и сборку текста выполняет CPU.

По умолчанию энкодер видит весь фрагмент. Для CTC и RNN-T можно передать `--context 160`, `320` или `640`, чтобы применить ограниченный правый контекст в миллисекундах при пакетной обработке WAV. Для сравнения с официальной моделью PyTorch на CPU добавьте `--verify`. В JSON появится совпадение текстов по каждой голове или косинусное сходство для SSL.

## Создание окружения с нуля

На Windows из корня проекта выполните:

```powershell
uv venv pyenv --python 3.12
uv pip install --python .\pyenv\Scripts\python.exe -r Python/requirements.txt
.\pyenv\Scripts\python.exe Python/download.py
. .\pyenv\Scripts\Activate.ps1
```

На Linux установите системную библиотеку PortAudio (в Debian/Ubuntu пакет `libportaudio2`) и выполните:

```sh
uv venv pyenv --python 3.12
uv pip install --python pyenv/bin/python -r Python/requirements.txt
. pyenv/bin/activate
python Python/download.py
```

Точные ревизии трёх вариантов зафиксированы в `Python/download.py`. [Карточка модели GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4)

## Лицензия

Собственный код и документация Speech Desktop распространяются по [лицензии MIT](LICENSE). Сторонние зависимости и нативные библиотеки распространяются на условиях их правообладателей. Контрольные точки GigaAM-v4 скачиваются отдельно с собственным файлом MIT License, в котором указан правообладатель Giga. При распространении пакетов моделей сохраняйте этот файл.
