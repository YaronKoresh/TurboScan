@echo off
cd /d %~dp0
cd ..

set "PYTHON_DIR=%LOCALAPPDATA%\Programs\Python\Python311"
set "PYTHON_EXE="
set "MIN_MAJOR=3"
set "MIN_MINOR=8"

echo Checking for prerequisites...

call :find_python
if not defined PYTHON_EXE (
    echo [INFO] No suitable Python ^(%MIN_MAJOR%.%MIN_MINOR% or newer^) found on this machine.
    goto install_python_prompt
)

:after_python
echo  - Python: Found at "%PYTHON_EXE%"

goto main

:install_python_prompt
echo [INFO] Now installing Python 3.11.5 for the current user...
set "PYTHON_INSTALLER_URL=https://www.python.org/ftp/python/3.11.5/python-3.11.5-amd64.exe"
set "INSTALLER_PATH=%TEMP%\python_installer.exe"
echo Downloading Python 3.11.5 installer...
powershell -NoProfile -Command "(New-Object System.Net.WebClient).DownloadFile('%PYTHON_INSTALLER_URL%', '%INSTALLER_PATH%')"
if %errorlevel% neq 0 ( goto end_error )
call :verify_signature "%INSTALLER_PATH%" "Python Software Foundation"
if errorlevel 1 ( del "%INSTALLER_PATH%" >nul 2>nul & goto end_error )
start /wait "" "%INSTALLER_PATH%" /quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 TargetDir="%PYTHON_DIR%"
del "%INSTALLER_PATH%"
powershell -NoProfile -Command "$d='%PYTHON_DIR%'; $s=$d+'\Scripts'; $p=[Environment]::GetEnvironmentVariable('Path','User'); $parts=@($p -split ';' | Where-Object { $_ -and $_ -ne $d -and $_ -ne $s }); [Environment]::SetEnvironmentVariable('Path',((@($d,$s)+$parts) -join ';'),'User')"
set "PATH=%PYTHON_DIR%;%PYTHON_DIR%\Scripts;%PATH%"
set "PYTHON_EXE=%PYTHON_DIR%\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Python installation did not create "%PYTHON_EXE%".
    echo [ERROR] If an all-users Python 3.11.5 is installed, uninstall it first and re-run.
    goto end_error
)
echo [SUCCESS] Python installed.
goto after_python

:main
pip install -e ".[dev]"
goto end_success

:end_error
echo.
echo [ERROR]
echo.
pause
exit /b 1

:end_success
pause
exit /b 0

:find_python
call :try_python "%PYTHON_DIR%\python.exe"
if defined PYTHON_EXE exit /b 0
for %%V in (3.11 3) do (
    if not defined PYTHON_EXE (
        for /f "delims=" %%i in ('py -%%V -c "import sys;print(sys.executable)" 2^>nul') do (
            if not defined PYTHON_EXE call :try_python "%%i"
        )
    )
)
if defined PYTHON_EXE exit /b 0
for /f "delims=" %%i in ('where python 2^>nul') do (
    if not defined PYTHON_EXE call :try_python "%%i"
)
exit /b 0

:try_python
if not exist "%~1" exit /b 1
"%~1" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (%MIN_MAJOR%,%MIN_MINOR%) else 1)" >nul 2>nul
if errorlevel 1 exit /b 1
set "PYTHON_EXE=%~1"
exit /b 0
