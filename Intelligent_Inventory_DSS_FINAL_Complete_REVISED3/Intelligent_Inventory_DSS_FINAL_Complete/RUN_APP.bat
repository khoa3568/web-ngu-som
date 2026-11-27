@echo off
setlocal
cd /d "%~dp0"
title Intelligent Inventory DSS - FINAL
echo ==================================================
echo     INTELLIGENT INVENTORY DSS - FINAL
echo ==================================================
set "PATH=%PATH%;C:\Windows\System32;C:\Windows"
where ollama >nul 2>nul
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "PATH=%PATH%;%LOCALAPPDATA%\Programs\Ollama"
)
echo.
echo Checking Python...
python -m streamlit --version >nul 2>nul
if not errorlevel 1 (
  python -m streamlit run app.py
  goto end
)
py -m streamlit --version >nul 2>nul
if not errorlevel 1 (
  py -m streamlit run app.py
  goto end
)
echo Python/Streamlit not found. Install dependencies using README instructions.
pause
:end
pause
