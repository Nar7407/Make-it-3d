@echo off
cd /d "%~dp0"
python anaglyph_desktop.py
if errorlevel 1 (
    echo.
    echo [ERROR] Anaglyph Desktop exited with code %errorlevel%.
    pause
)
