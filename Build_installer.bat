@echo off
REM Builds dist\Curvex-Setup-<version>.exe
REM Needs Inno Setup 6 (free): https://jrsoftware.org/isdl.php
cd /d "%~dp0"
set VERSION=1.0.0
if not exist "dist\Curvex\Curvex.exe" (
    echo dist\Curvex\Curvex.exe not found: run Build_exe.bat first.
    pause
    exit /b 1
)
set ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe
if not exist "%ISCC%" set ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe
if not exist "%ISCC%" set ISCC=%LocalAppData%\Programs\Inno Setup 6\ISCC.exe
if not exist "%ISCC%" (
    echo Inno Setup 6 not found. Install it from https://jrsoftware.org/isdl.php
    pause
    exit /b 1
)
"%ISCC%" /DMyAppVersion=%VERSION% installer\curvex.iss
echo.
echo Done: dist\Curvex-Setup-%VERSION%.exe
pause
