@echo off
setlocal
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONHOME="
set "PYTHONPATH="
set "PATH=%~dp0runtime;%~dp0runtime\DLLs;%SystemRoot%\System32;%SystemRoot%"
set "LANZA_PYTHON=%~dp0runtime\python.exe"
if not exist "%LANZA_PYTHON%" set "LANZA_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%LANZA_PYTHON%" (
    echo Run SETUP_WINDOWS.bat once before using this launcher.
    pause
    exit /b 1
)
"%LANZA_PYTHON%" -I -B -u "%~dp0lanza.py" --legacy
if errorlevel 1 pause
endlocal
