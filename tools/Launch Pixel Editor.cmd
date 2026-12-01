@echo off
setlocal
set "pixel_editor_python=%~dp0..\.venv\Scripts\python.exe"
if not exist "%pixel_editor_python%" set "pixel_editor_python=python"
"%pixel_editor_python%" -B "%~dp0pixel_editor.py" %*
if errorlevel 1 pause
