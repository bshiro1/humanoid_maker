@echo off
rem Humanoid Maker from any folder: humanoid make ... / look / export / find / studio / mcp / doctor
setlocal
set "HM_ROOT=%~dp0"
set "PYTHONPATH=%HM_ROOT%;%PYTHONPATH%"
set "HM_PY=%HM_ROOT%.venv\Scripts\python.exe"
if exist "%HM_PY%" "%HM_PY%" -c "" >nul 2>nul && goto run
rem The folder was moved: the bundled Python still works when it is told where the packages are
for /d %%d in ("%HM_ROOT%.python\cpython-*") do if exist "%%d\python.exe" set "HM_PY=%%d\python.exe"
if exist "%HM_PY%" "%HM_PY%" -c "" >nul 2>nul && (set "PYTHONPATH=%HM_ROOT%.;%HM_ROOT%.venv\Lib\site-packages" & goto run)
set "HM_PY=python"
where python >nul 2>nul && goto run
echo Python 3.11 or newer was not found. Get it from python.org, then see README.md. 1>&2
exit /b 1
:run
"%HM_PY%" -P -m hm %*
exit /b %errorlevel%
