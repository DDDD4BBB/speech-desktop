@echo off
setlocal
cd /d "%~dp0"
if exist "..\pyenv\Lib\site-packages\openvino\libs\openvino_c.dll" set "PATH=%~dp0..\pyenv\Lib\site-packages\openvino\libs;%PATH%"
if exist "target\release\speech-desktop.exe" (
    "target\release\speech-desktop.exe"
) else if exist "target\debug\speech-desktop.exe" (
    "target\debug\speech-desktop.exe"
) else (
    cargo run --locked -p speech-desktop
)
if errorlevel 1 pause
