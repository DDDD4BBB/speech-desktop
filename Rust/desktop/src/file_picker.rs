use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf};
use windows_sys::Win32::UI::Controls::Dialogs::{
    CommDlgExtendedError, GetOpenFileNameW, OFN_ALLOWMULTISELECT, OFN_EXPLORER, OFN_FILEMUSTEXIST,
    OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW,
};

pub(super) fn pick_audio(russian: bool) -> Result<Vec<PathBuf>, u32> {
    let mut buffer = vec![0u16; 65_536];
    let (audio, all) = if russian {
        ("Аудио", "Все файлы")
    } else {
        ("Audio", "All files")
    };
    let filter: Vec<u16> = format!(
        "{audio}\0*.wav;*.mp3;*.flac;*.ogg;*.opus;*.m4a;*.aac;*.wma;*.aiff;*.webm;*.mp4\0{all}\0*.*\0\0"
    )
    .encode_utf16()
    .collect();
    let mut options = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        lpstrFilter: filter.as_ptr(),
        nFilterIndex: 1,
        lpstrFile: buffer.as_mut_ptr(),
        nMaxFile: buffer.len() as u32,
        Flags: OFN_ALLOWMULTISELECT
            | OFN_EXPLORER
            | OFN_FILEMUSTEXIST
            | OFN_PATHMUSTEXIST
            | OFN_NOCHANGEDIR,
        ..Default::default()
    };
    // The filter and writable selection buffer outlive the synchronous Win32 call.
    if unsafe { GetOpenFileNameW(&mut options) } == 0 {
        // Win32 reports cancellation as zero and returns a code on failure.
        return match unsafe { CommDlgExtendedError() } {
            0 => Ok(Vec::new()),
            error => Err(error),
        };
    }

    let mut paths = buffer
        .split(|unit| *unit == 0)
        .take_while(|part| !part.is_empty())
        .map(|part| PathBuf::from(OsString::from_wide(part)));
    let Some(first) = paths.next() else {
        return Ok(Vec::new());
    };
    // A single selection is a full path. Multiple selections start with the directory.
    let mut files: Vec<_> = paths.map(|name| first.join(name)).collect();
    if files.is_empty() {
        files.push(first);
    }
    Ok(files)
}

pub(super) fn pick_folder(russian: bool) -> std::io::Result<Option<String>> {
    use std::{io, ptr};
    use windows_sys::Win32::{
        System::Com::{CoInitializeEx, CoTaskMemFree, CoUninitialize, COINIT_APARTMENTTHREADED},
        UI::Shell::{
            SHBrowseForFolderW, SHGetPathFromIDListEx, BIF_NEWDIALOGSTYLE, BIF_RETURNONLYFSDIRS,
            BROWSEINFOW, GPFIDL_DEFAULT,
        },
    };

    // The picker runs on a dedicated thread. The modern dialog requires an STA.
    let status = unsafe { CoInitializeEx(ptr::null(), COINIT_APARTMENTTHREADED as u32) };
    if status < 0 {
        return Err(io::Error::other(format!("COM error {status:#x}")));
    }

    let title: Vec<u16> = if russian {
        "Выберите папку результатов"
    } else {
        "Select the results folder"
    }
    .encode_utf16()
    .chain([0])
    .collect();
    let mut display_name = [0u16; 260];
    let options = BROWSEINFOW {
        pszDisplayName: display_name.as_mut_ptr(),
        lpszTitle: title.as_ptr(),
        ulFlags: BIF_NEWDIALOGSTYLE | BIF_RETURNONLYFSDIRS,
        ..Default::default()
    };
    let mut buffer = vec![0u16; 32_768];
    // All buffers outlive the Win32 calls. Release the shell item before uninitializing COM.
    let (selected, resolved) = unsafe {
        let item = SHBrowseForFolderW(&options);
        let selected = !item.is_null();
        let resolved = selected
            && SHGetPathFromIDListEx(
                item,
                buffer.as_mut_ptr(),
                buffer.len() as u32,
                GPFIDL_DEFAULT,
            ) != 0;
        if selected {
            CoTaskMemFree(item.cast());
        }
        CoUninitialize();
        (selected, resolved)
    };
    if !selected {
        return Ok(None);
    }
    if !resolved {
        return Err(io::Error::other(
            "Could not resolve the selected folder to a path",
        ));
    }
    let end = buffer
        .iter()
        .position(|unit| *unit == 0)
        .unwrap_or(buffer.len());
    String::from_utf16(&buffer[..end])
        .map(Some)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}
