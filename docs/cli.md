# Распознавание без графического интерфейса

`speech-cli` можно вызывать из скрипта или передать ИИ-агенту как консольный инструмент. Соберите его без Slint из корня проекта.

```sh
cargo build --locked --release --manifest-path Rust/Cargo.toml -p speech-desktop --no-default-features --bin speech-cli
```

Исполняемый файл находится в `Rust/target/release/`. В Windows его имя — `speech-cli.exe`. Для распознавания нужны FFmpeg, пакет модели и библиотеки выбранного бэкенда из раздела [«Стороннее ПО»](setup.md#стороннее-по). Переменная `SPEECH_BACKENDS` указывает на корневой каталог с подкаталогами бэкендов.

```sh
Rust/target/release/speech-cli models openvino
Rust/target/release/speech-cli transcribe openvino CPU rnnt "data/middle.wav"
```

- `models <backend>` возвращает JSON-массив с идентификаторами моделей и списками допустимых контекстов для пакетного и потокового режимов.
- `transcribe <backend> <device> <model> <file> [batch|stream] [context-ms]` распознаёт локальный файл. По умолчанию используется пакетный режим и первый доступный контекст для него. Команда предназначена для моделей, возвращающих текст.
- При успехе `stdout` содержит одно значение JSON в UTF-8. В отчёте распознавания `e2e` содержит текст с пунктуацией, `raw` — исходный текст, а `seconds` — длительность аудио. При ошибке процесс возвращает ненулевой код и пишет диагностику в `stderr`.

Допустимые имена бэкендов — `openvino`, `vulkan`, `rocm` и `cuda`. Идентификатор устройства выбирается по правилам бэкенда, например `CPU` для OpenVINO.

`speech-desktop` без аргументов открывает окно. Те же команды с `--headless` запускаются без окна.

```sh
speech-desktop --headless transcribe openvino CPU rnnt "data/middle.wav"
```

## Подключение ИИ-агента по MCP

Укажите путь к одному из собранных бинарников и аргумент `--mcp` в настройках MCP-клиента. Сервер работает через стандартные потоки процесса. Пример для клиента с конфигурацией `mcpServers` в Windows.

```json
{
  "mcpServers": {
    "speech": {
      "command": "C:/Python/speech-desktop/Rust/target/release/speech-cli.exe",
      "args": ["--mcp", "openvino", "CPU", "rnnt"]
    }
  }
}
```

Можно также указать `speech-desktop.exe` с аргументами `["--headless", "--mcp", "openvino", "CPU", "rnnt"]`. Если передать только `--mcp`, сервер использует OpenVINO, CPU и модель `rnnt`. Для запуска нужны FFmpeg и библиотеки выбранного бэкенда в окружении MCP-клиента.

Инструмент `transcribe` принимает `{"file": "C:/audio/recording.wav"}`. Передавайте абсолютный путь к локальному аудиофайлу на той же машине. Сервер выполняет пакетное распознавание и возвращает значение `e2e` как текст в `content[0].text`. Если распознавание завершилось ошибкой, результат содержит `isError: true` и описание ошибки.
