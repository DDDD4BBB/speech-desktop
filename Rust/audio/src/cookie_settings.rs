use anyhow::{Context, Result};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

fn setting() -> Result<PathBuf> {
    Ok(dirs::config_local_dir()
        .context("Не удалось найти каталог настроек пользователя")?
        .join("speech-desktop")
        .join("youtube-cookie-path"))
}

/// Запоминает путь к выбранному пользователем файлу cookies для YouTube.
///
/// # Errors
/// Возвращает ошибку доступа к файлу или записи настройки.
pub fn select_youtube_cookies(path: &Path) -> Result<()> {
    let path = std::path::absolute(path).context("Не удалось определить путь к файлу cookies")?;
    read_youtube_cookies(&path)?;
    save_path(&setting()?, &path).context("Не удалось сохранить путь к cookies")
}

pub(crate) fn read_youtube_cookies(path: &Path) -> Result<String> {
    let text = fs::read_to_string(path).context("Не удалось прочитать файл cookies YouTube")?;
    anyhow::ensure!(
        text.lines()
            .any(|line| crate::video::parse_youtube_cookie(line).is_some()),
        "Нужен файл cookies YouTube в формате Netscape (.txt)"
    );
    Ok(text)
}

/// Удаляет путь, сохранённый в настройках приложения.
///
/// # Errors
/// Возвращает ошибку, если настройки недоступны для записи.
pub fn clear_youtube_cookies() -> Result<()> {
    match fs::remove_file(setting()?) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result.context("Не удалось убрать путь к cookies"),
    }
}

fn save_path(setting: &Path, path: &Path) -> Result<()> {
    let text = path
        .to_str()
        .context("Путь к cookies должен поддерживать UTF-8")?;
    let dir = setting
        .parent()
        .context("Не удалось определить каталог настроек")?;
    fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(text.as_bytes())?;
    temp.persist(setting)?;
    Ok(())
}

fn saved_path(setting: &Path) -> Result<Option<PathBuf>> {
    match fs::read_to_string(setting) {
        Ok(text) => Ok(Some(text.into())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Возвращает сохранённый путь или путь из `SPEECH_YOUTUBE_COOKIES`.
///
/// # Errors
/// Возвращает ошибку чтения сохранённой настройки.
pub fn youtube_cookie_path() -> Result<Option<PathBuf>> {
    let env = std::env::var_os("SPEECH_YOUTUBE_COOKIES").map(PathBuf::from);
    match setting() {
        Ok(path) => Ok(saved_path(&path)?.or(env)),
        Err(_) => Ok(env),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembers_and_replaces_selected_path() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let setting = dir.path().join("settings/cookies");
        assert_eq!(saved_path(&setting)?, None);
        for name in ["первый файл.txt", "second.txt"] {
            let file = dir.path().join(name);
            save_path(&setting, &file)?;
            assert_eq!(saved_path(&setting)?, Some(file));
        }
        Ok(())
    }
}
