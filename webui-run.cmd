@echo off
rem Checks the installation, installs what is missing, and starts the web page.
rem Arguments are passed on to the server, for example: webui-run.cmd --port 7870
rem Your own settings go in webui-user.cmd, see README.md.

setlocal
title Kyoko Diffusion
cd /d "%~dp0"

set "MODELS="
set "PYTHON="
set "SERVER_ARGS="
if exist "%~dp0webui-user.cmd" call "%~dp0webui-user.cmd"

rem --- models -----------------------------------------------------------------
if defined MODELS goto check_models
set "MODELS=%~dp0models"
if not exist "%MODELS%\Stable-diffusion\" if exist "%~dp0..\stable-diffusion-webui\models\Stable-diffusion\" set "MODELS=%~dp0..\stable-diffusion-webui\models"
:check_models
for %%I in ("%MODELS%") do set "MODELS=%%~fI"
if exist "%MODELS%\Stable-diffusion\" goto models_found
echo Error: there is no folder "%MODELS%\Stable-diffusion".
echo Create it and put an SDXL checkpoint in it, or set MODELS in webui-user.cmd.
goto failed
:models_found

rem --- Python -----------------------------------------------------------------
set "VENV=%~dp0.venv\Scripts\python.exe"
if exist "%VENV%" goto venv_found
if defined PYTHON goto check_python
for /f "delims=" %%I in ('py -3.11 -c "import sys; print(sys.executable)" 2^>NUL') do set "PYTHON=%%I"
if defined PYTHON goto check_python
for /f "delims=" %%I in ('uv python find --no-project 3.11 2^>NUL') do set "PYTHON=%%I"
if defined PYTHON goto check_python
set "PYTHON=python"
:check_python
"%PYTHON%" -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" >NUL 2>NUL
if not errorlevel 1 goto make_venv
echo Error: Python 3.11 was not found.
echo Install it from https://www.python.org/downloads/ or set PYTHON in webui-user.cmd.
goto failed
:make_venv
echo Creating .venv
"%PYTHON%" -m venv "%~dp0.venv"
if errorlevel 1 goto failed
:venv_found
"%VENV%" -c "" >NUL 2>NUL
if not errorlevel 1 goto check_install
echo Error: the Python in .venv does not start. Its Python 3.11 was probably moved or removed.
echo Delete the folder .venv and start again.
goto failed

rem --- packages and graphics card ---------------------------------------------
:check_install
echo Checking the installation
"%VENV%" scripts\check_install.py
if not errorlevel 1 goto start
if errorlevel 2 goto failed
echo Installing the packages of requirements.txt. The first time this downloads about 3 GB.
"%VENV%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
"%VENV%" scripts\check_install.py
if errorlevel 1 goto failed

rem --- start ------------------------------------------------------------------
:start
set "DIRS="
if exist "%MODELS%\Lora\" set DIRS=%DIRS% --lora-dir "%MODELS%\Lora"
if exist "%MODELS%\ESRGAN\" set DIRS=%DIRS% --upscaler-dir "%MODELS%\ESRGAN"
if exist "%MODELS%\RealESRGAN\" set DIRS=%DIRS% --upscaler-dir "%MODELS%\RealESRGAN"
if exist "%MODELS%\..\embeddings\" set DIRS=%DIRS% --embeddings-dir "%MODELS%\..\embeddings"
if not exist "%~dp0wildcards\" mkdir "%~dp0wildcards"
set DIRS=%DIRS% --wildcards-dir "%~dp0wildcards"
echo Models: "%MODELS%"
"%VENV%" -m kyoko.server --ckpt-dir "%MODELS%\Stable-diffusion" %DIRS% --autolaunch %SERVER_ARGS% %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Kyoko Diffusion was not started, or stopped with an error.
if not defined KYOKO_NO_PAUSE pause
exit /b 1
