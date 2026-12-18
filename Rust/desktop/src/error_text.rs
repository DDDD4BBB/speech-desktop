use std::io;

pub(super) fn describe(error: &anyhow::Error, russian: bool) -> String {
    let details_label = if russian {
        "Диагностика"
    } else {
        "Diagnostic details"
    };
    let mut messages = Vec::new();
    let mut details = Vec::new();
    for cause in error.chain() {
        let message = cause.to_string();
        let translated = translate(&message, russian).or_else(|| {
            let io = cause.downcast_ref::<io::Error>()?;
            let (en, ru) = match io.kind() {
                io::ErrorKind::NotFound => (
                    "File or library not found",
                    "Файл или библиотека не найдены",
                ),
                io::ErrorKind::PermissionDenied => ("Access denied", "Доступ запрещён"),
                io::ErrorKind::OutOfMemory => ("Out of memory", "Недостаточно памяти"),
                _ => return None,
            };
            details.push(message.clone());
            Some(if russian { ru } else { en }.into())
        });
        if let Some(text) = translated {
            if !messages.contains(&text) {
                messages.push(text);
            }
        } else {
            details.push(message);
        }
    }
    if !details.is_empty() {
        messages.push(format!("{details_label}: {}", details.join(" · ")));
    }
    messages.join("\n")
}

fn translate(message: &str, russian: bool) -> Option<String> {
    let entries = [
        ("Could not find the user settings folder", "Не удалось найти каталог настроек пользователя"),
        ("Could not resolve the cookies file path", "Не удалось определить путь к файлу cookies"),
        ("Could not save the cookies file path", "Не удалось сохранить путь к cookies"),
        ("Could not read the YouTube cookies file", "Не удалось прочитать файл cookies YouTube"),
        ("A YouTube cookies file in Netscape (.txt) format is required", "Нужен файл cookies YouTube в формате Netscape (.txt)"),
        ("Could not remove the cookies file path", "Не удалось убрать путь к cookies"),
        ("The cookies file path must be valid UTF-8", "Путь к cookies должен поддерживать UTF-8"),
        ("Could not resolve the settings folder", "Не удалось определить каталог настроек"),
        ("Invalid UTF-8 path", "Путь должен быть в кодировке UTF-8"),
        ("No audio track is available for this post", "В публикации нет доступной аудиодорожки"),
        ("Download cancelled", "Загрузка отменена"),
        ("YouTube rejected the download with cookies. Update the file or remove it in Settings to sign in through the browser", "YouTube отклонил загрузку с cookies. Обновите файл или уберите его в настройках для входа через браузер"),
        ("YouTube rejected the retry after browser sign-in. Check whether the video is accessible in the separate profile", "YouTube отклонил повторную загрузку аудио через браузер. Проверьте доступ к ролику в отдельном профиле"),
        ("An HTTP(S) video link is required", "Нужна HTTP(S)-ссылка на видео"),
        ("The Telluride downloader exited without returning a result", "Загрузчик Telluride завершил работу без результата"),
        ("The decoder returned an empty audio track", "Декодер вернул пустую дорожку"),
        ("batch context unavailable", "Пакетный контекст недоступен"),
        (
            "stream context unavailable",
            "Потоковый контекст недоступен",
        ),
        (
            "batch encoder profiles unavailable",
            "Профили пакетного энкодера недоступны",
        ),
        (
            "missing compiled encoder",
            "Скомпилированный энкодер недоступен",
        ),
        (
            "unsupported GigaAM variant",
            "Вариант GigaAM не поддерживается",
        ),
        ("empty feature block", "Пустой блок признаков"),
        (
            "The selected model produces audio features instead of text",
            "Выбранная модель извлекает признаки аудио и не распознаёт текст",
        ),
        (
            "invalid SSL dimensions",
            "Недопустимая размерность признаков SSL",
        ),
        (
            "non-finite SSL features",
            "Признаки SSL содержат NaN или бесконечность",
        ),
        ("missing ONNX Runtime host", "Не найден ONNX Runtime"),
        (
            "Vulkan provider ignored the requested adapter index",
            "Vulkan не использовал выбранный адаптер",
        ),
        (
            "no WebGPU plugin device",
            "Плагин WebGPU не нашёл устройство",
        ),
        (
            "invalid Vulkan selector",
            "Недопустимый идентификатор устройства Vulkan",
        ),
        (
            "missing Vulkan backend directory",
            "Не найден каталог бэкенда Vulkan",
        ),
        (
            "launch Vulkan adapter probe",
            "Не удалось запустить проверку адаптеров Vulkan",
        ),
        ("CUDA worker stopped", "Процесс CUDA завершился"),
        (
            "Install speech-cuda in cuda/runtime and the NVIDIA TensorRT and CUDA libraries",
            "Установите speech-cuda в cuda/runtime и библиотеки NVIDIA TensorRT и CUDA",
        ),
        (
            "selected HIP device is unavailable",
            "Выбранное устройство HIP недоступно",
        ),
        (
            "missing HIP runtime directory",
            "Не найден каталог HIP Runtime",
        ),
        (
            "missing AMD runtime directory",
            "Не найден каталог AMD Runtime",
        ),
        (
            "missing ROCm backend directory",
            "Не найден каталог бэкенда ROCm",
        ),
        (
            "load AMD HIP runtime",
            "Не удалось загрузить AMD HIP Runtime",
        ),
        (
            "MIGraphX returned a null handle",
            "MIGraphX не создал объект",
        ),
        (
            "incompatible MIGraphX ports",
            "Несовместимые порты MIGraphX",
        ),
        ("incompatible IR ports", "Несовместимые порты OpenVINO IR"),
        ("missing input", "Отсутствует вход графа"),
        ("missing output", "Отсутствует выход графа"),
        ("missing graph output", "Отсутствует выход графа"),
        ("expected FP32", "Ожидался тип FP32"),
        ("expected INT64", "Ожидался тип INT64"),
        ("expected scalar", "Ожидалось скалярное значение"),
        ("wrong input size", "Недопустимый размер входных данных"),
        (
            "unexpected input size",
            "Недопустимый размер входных данных",
        ),
        ("missing model directory", "Не найден каталог модели"),
        ("Batch processing cancelled", "Пакетная обработка отменена"),
        (
            "Batch processing requires a file or URL",
            "Для пакетной обработки нужен файл или ссылка",
        ),
        (
            "The job settings differ from the loaded model",
            "Параметры задания отличаются от загруженной модели",
        ),
    ];
    if let Some((en, ru)) = entries
        .iter()
        .find(|&&(en, ru)| message == en || message == ru)
    {
        return Some(if russian { *ru } else { *en }.into());
    }
    let prefixes = [
        (
            "Unsupported audio track protocol: ",
            "Неподдерживаемый протокол аудиодорожки: ",
        ),
        ("Reading ", "Чтение файла "),
        ("parse ", "Разбор графа "),
        ("compile ", "Компиляция графа "),
        ("load MIGraphX from ", "Загрузка MIGraphX из "),
        ("load HIP from ", "Загрузка HIP из "),
        ("register ", "Регистрация провайдера "),
        ("Execution provider: ", "Провайдер выполнения: "),
        ("Vulkan adapter discovery: ", "Поиск адаптеров Vulkan: "),
        ("unsupported dtype ", "Неподдерживаемый тип данных "),
        (
            "unsupported ONNX port type ",
            "Неподдерживаемый тип порта ONNX ",
        ),
    ];
    prefixes.iter().find_map(|&(en, ru)| {
        message
            .strip_prefix(en)
            .or_else(|| message.strip_prefix(ru))
            .map(|value| format!("{}{value}", if russian { ru } else { en }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn localizes_context_and_keeps_native_diagnostics() {
        let error = anyhow::anyhow!("CL_BUILD_PROGRAM_FAILURE (-11)")
            .context("compile C:\\models\\encoder.xml");
        assert_eq!(
            describe(&error, true),
            "Компиляция графа C:\\models\\encoder.xml\nДиагностика: CL_BUILD_PROGRAM_FAILURE (-11)"
        );
        let error = anyhow::anyhow!("Пакетная обработка отменена");
        assert_eq!(describe(&error, false), "Batch processing cancelled");
    }
}
