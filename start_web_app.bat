@echo off
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
  "venv\Scripts\python.exe" "app\web_app.py"
) else (
  py "app\web_app.py"
)
if errorlevel 1 (
  echo.
  echo DriveSense could not start. Check that the project dependencies are installed.
  pause
)
