@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements-core.txt -r requirements-dev.txt || exit /b 1
if not exist ".env" copy ".env.example" ".env" >nul
echo Core setup completed. Use start_backend.bat or python -m rag.cli --help.
