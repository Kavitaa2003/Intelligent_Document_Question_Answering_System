@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip || exit /b 1
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt || exit /b 1
if not exist ".env" copy ".env.example" ".env" >nul
echo Setup completed. Start backend and UI in separate windows.
