use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Browser {
    Chrome,
    Edge,
    Chromium,
}

fn identify(name: &str) -> Option<Browser> {
    match name.to_ascii_lowercase().as_str() {
        "chrome.exe" | "google-chrome" | "google-chrome-stable" | "com.google.chrome" => {
            Some(Browser::Chrome)
        }
        "msedge.exe" | "microsoft-edge" | "microsoft-edge-stable" | "com.microsoft.edge" => {
            Some(Browser::Edge)
        }
        "chromium.exe"
        | "chromium"
        | "chromium-browser"
        | "org.chromium.chromium"
        | "chromium_chromium" => Some(Browser::Chromium),
        _ => None,
    }
}

#[cfg(windows)]
fn default_exe() -> Option<PathBuf> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt};
    use windows_sys::Win32::UI::Shell::{
        AssocQueryStringW, ASSOCF_IS_PROTOCOL, ASSOCSTR_EXECUTABLE,
    };
    let mut buffer = vec![0u16; 32768];
    let mut len = buffer.len() as u32;
    // SAFETY: both input strings are NUL-terminated and buffer has len writable UTF-16 units.
    let result = unsafe {
        AssocQueryStringW(
            ASSOCF_IS_PROTOCOL,
            ASSOCSTR_EXECUTABLE,
            windows_sys::w!("https"),
            windows_sys::w!("open"),
            buffer.as_mut_ptr(),
            &mut len,
        )
    };
    if result != 0 {
        return None;
    }
    let end = buffer.iter().position(|&c| c == 0)?;
    let path = PathBuf::from(OsString::from_wide(&buffer[..end]));
    (path.is_absolute() && path.is_file()).then_some(path)
}

#[cfg(windows)]
fn candidates() -> (Option<Browser>, Vec<(Browser, PathBuf)>) {
    let mut apps = Vec::new();
    for root in ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"] {
        if let Some(dir) = std::env::var_os(root) {
            for (kind, name) in [
                (Browser::Chrome, "Google/Chrome/Application/chrome.exe"),
                (Browser::Edge, "Microsoft/Edge/Application/msedge.exe"),
                (Browser::Chromium, "Chromium/Application/chrome.exe"),
            ] {
                let path = Path::new(&dir).join(name);
                if path.is_file() {
                    apps.push((kind, path));
                }
            }
        }
    }
    let preferred = default_exe().and_then(|path| {
        let kind = apps
            .iter()
            .find(|(_, p)| p == &path)
            .map(|(k, _)| *k)
            .or_else(|| identify(path.file_name()?.to_str()?))?;
        apps.insert(0, (kind, path));
        Some(kind)
    });
    (preferred, apps)
}

#[cfg(not(windows))]
fn candidates() -> (Option<Browser>, Vec<(Browser, PathBuf)>) {
    use std::{os::unix::fs::PermissionsExt, process::Command};
    let preferred = [
        (
            "xdg-mime",
            ["query", "default", "x-scheme-handler/https"].as_slice(),
        ),
        ("xdg-settings", ["get", "default-web-browser"].as_slice()),
    ]
    .into_iter()
    .find_map(|(tool, args)| {
        let output = Command::new(tool).args(args).output().ok()?;
        if !output.status.success() {
            return None;
        }
        let id = std::str::from_utf8(&output.stdout)
            .ok()?
            .trim()
            .strip_suffix(".desktop")?;
        identify(id)
    });
    let mut apps = Vec::new();
    if let Some(path) = std::env::var_os("PATH") {
        for name in [
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "microsoft-edge",
            "microsoft-edge-stable",
        ] {
            if let Some(exe) = std::env::split_paths(&path)
                .filter(|dir| dir.is_absolute())
                .map(|dir| dir.join(name))
                .find(|p| {
                    p.metadata()
                        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
                })
            {
                if let Some(kind) = identify(name) {
                    apps.push((kind, exe));
                }
            }
        }
    }
    (preferred, apps)
}

fn choose(preferred: Option<Browser>, apps: &[(Browser, PathBuf)]) -> Option<&(Browser, PathBuf)> {
    apps.iter()
        .find(|(kind, _)| Some(*kind) == preferred)
        .or_else(|| apps.first())
}

pub(super) fn browser() -> Result<PathBuf> {
    let (preferred, apps) = candidates();
    let (_, exe) = choose(preferred, &apps)
        .context("Для входа в YouTube установите Chrome, Edge или Chromium")?;
    Ok(exe.clone())
}

pub(super) fn profile_name(exe: &Path) -> &'static str {
    match exe.file_name().and_then(|n| n.to_str()).and_then(identify) {
        Some(Browser::Edge) => "youtube-profile-edge",
        Some(Browser::Chromium) => "youtube-profile-chromium",
        _ => "youtube-profile",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefers_available_browser_and_falls_back() {
        let apps = [
            (Browser::Chrome, PathBuf::from("chrome")),
            (Browser::Edge, PathBuf::from("edge")),
        ];
        assert_eq!(choose(identify("MSEdge.exe"), &apps), Some(&apps[1]));
        assert_eq!(
            choose(identify("microsoft-edge-stable"), &apps),
            Some(&apps[1])
        );
        assert_eq!(choose(identify("firefox"), &apps), Some(&apps[0]));
        assert_eq!(choose(identify("chromium"), &apps), Some(&apps[0]));
        assert!(choose(None, &[]).is_none());
    }
    #[test]
    #[ignore = "requires a supported browser installed on the system"]
    fn installed_browser() -> Result<()> {
        let path = browser()?;
        eprintln!("Selected browser: {}", path.display());
        assert!(path.is_file());
        Ok(())
    }
}
