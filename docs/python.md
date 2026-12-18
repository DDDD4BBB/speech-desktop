# Python-примеры и тестовая запись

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

Для Python-примеров и аппаратных тестов подготовьте `data/middle.wav`: восемь секунд речи в моно PCM 16 кГц. Подставьте путь к своей записи. Для воспроизведения приведённых выше исторических результатов нужен фрагмент **39:11,996–39:19,996** пресс-конференции Банка России от 23 октября 2026 года.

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
