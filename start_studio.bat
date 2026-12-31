@echo off
rem Double-click me: opens the studio, a page in your browser with every control and a live 3D view.
rem Nothing gets installed when the folders .venv and .python came along. Without them any Python 3.11 or newer will do.
setlocal EnableExtensions DisableDelayedExpansion
title Humanoid Maker Studio
cd /d "%~dp0"
set "HM_ROOT=%~dp0"
set "HM_ENV=%LOCALAPPDATA%\HumanoidMaker\env"
set "HM_PY="
set "HM_BARE="

call :try "%HM_ROOT%.venv\Scripts\python.exe" ""
if defined HM_PY goto run
for /d %%D in ("%HM_ROOT%.python\cpython-*") do call :try "%%~fD\python.exe" "%HM_ROOT%.venv\Lib\site-packages"
if defined HM_PY goto run
call :try "%HM_ENV%\Scripts\python.exe" ""
if defined HM_PY goto run
for %%V in (3.13 3.12 3.11 3) do for /f "delims=" %%P in ('py -%%V -c "import sys; print(sys.executable)" 2^>nul') do call :try "%%P" ""
if defined HM_PY goto run
for /f "delims=" %%P in ('where python 2^>nul') do call :try "%%P" ""
if defined HM_PY goto run
if defined HM_BARE goto packages

echo.
echo  Humanoid Maker needs Python 3.11 or newer, and none was found on this computer.
echo.
echo   1. Get it for free from https://www.python.org/downloads/
echo      and tick "Add python.exe to PATH" in the installer.
echo   2. Double-click start_studio.bat again.
echo.
pause
exit /b 1

:packages
echo.
echo  This copy of Humanoid Maker came without the free Python packages it needs:
echo  numpy, scipy, numba, pillow and opencv.
echo.
echo  They can be installed now, once, only for this program, into this folder:
echo  %HM_ENV%
echo  That takes the internet, about 500 MB of disk and a few minutes.
echo.
choice /C YN /N /M "  Install them now? Press Y or N: "
if errorlevel 2 exit /b 1
if not errorlevel 1 exit /b 1
echo.
echo  Installing, please wait ...
set "PYTHONPATH="
"%HM_BARE%" -m venv "%HM_ENV%" && "%HM_ENV%\Scripts\python.exe" -m pip install --disable-pip-version-check --quiet numpy scipy numba pillow opencv-python-headless
call :try "%HM_ENV%\Scripts\python.exe" ""
if defined HM_PY goto run
echo.
echo  That did not work. The lines above say why. Is this computer online?
echo.
pause
exit /b 1

:run
set "PYTHONPATH=%HM_ROOT%;%HM_MORE%"
"%HM_PY%" -P -m hm.studio %*
if not errorlevel 1 exit /b 0
echo.
echo  The studio stopped with a problem. The lines above say what happened. Your character is kept.
echo  Start it again with a double-click. If it stops again, run: humanoid.bat doctor
echo.
pause
exit /b 1

rem ---- :try "python.exe" "more packages"   sets HM_PY when this Python runs and has everything, HM_BARE when only packages are missing
:try
if defined HM_PY goto :eof
if not exist "%~1" goto :eof
set "PYTHONPATH=%HM_ROOT%;%~2"
"%~1" -P -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul || goto :eof
if not defined HM_BARE set "HM_BARE=%~1"
"%~1" -P -c "import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in ('numpy', 'scipy', 'numba', 'PIL', 'cv2')))" >nul 2>nul || goto :eof
set "HM_PY=%~1"
set "HM_MORE=%~2"
goto :eof
