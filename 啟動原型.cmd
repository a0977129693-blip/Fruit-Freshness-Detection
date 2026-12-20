@echo off
cd /d "%~dp0"
set "FRUIT_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%FRUIT_PY%" set "FRUIT_PY=%~dp0..\work\yolo-env\Scripts\python.exe"
if not exist "%FRUIT_PY%" set "FRUIT_PY=%~dp0..\..\yolo-env\Scripts\python.exe"
if not exist "%FRUIT_PY%" set "FRUIT_PY=python"
"%FRUIT_PY%" -X utf8 -c "import ultralytics,torch" >nul 2>&1
if errorlevel 1 (
  echo Please install requirements-yolo.txt first. See README_YOLO.txt.
  pause
  exit /b 1
)
"%FRUIT_PY%" -X utf8 app.py
pause