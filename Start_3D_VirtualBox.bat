@echo off
cd /d "%~dp0"
python anaglyph_vm.py
if errorlevel 1 (
    echo.
    echo [ERROR] Anaglyph VirtualBox exited with code %errorlevel%.
    pause
)
