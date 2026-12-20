@echo off
REM Builds a standalone Curvex.exe in dist\Curvex\ (run Run_Curvex.bat once first).
cd /d "%~dp0"
".venv\Scripts\python.exe" -m pip install pyinstaller
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --windowed --name Curvex --collect-all OpenImageIO --icon assets\curvex.ico --add-data "fonts;fonts" --add-data "assets;assets" curvex.py
echo.
echo Done: dist\Curvex\Curvex.exe  (keep it next to its _internal folder)
pause
