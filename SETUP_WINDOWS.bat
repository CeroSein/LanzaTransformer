@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto packages
python -m venv .venv
if errorlevel 1 goto failed
:packages
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Ready. Drag your LANZA 19M Colab export ZIP onto IMPORT_MODEL.bat.
pause
exit /b 0
:failed
echo Setup failed. Check the Python version, internet connection, and error above.
pause
exit /b 1
