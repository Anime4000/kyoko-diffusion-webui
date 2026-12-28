@echo off
rem Starts an existing A1111 install for the parity dump, with the Torch version of this project.
rem Uses a separate folder for the venv, settings, extensions and outputs. The venv, settings and
rem extensions of the existing install are not used or changed.
rem
rem run_a1111.cmd <A1111 folder> <work folder>

setlocal
if "%~2"=="" (
    echo Usage: run_a1111.cmd ^<A1111 folder^> ^<work folder^>
    exit /b 1
)
set "A1111=%~f1"
set "WORK=%~f2"
if not exist "%A1111%\webui.bat" (
    echo No webui.bat in %A1111%
    exit /b 1
)

mkdir "%WORK%\extensions\a1111_dump\scripts" 2>NUL
copy /y "%~dp0scripts\kyoko_dump.py" "%WORK%\extensions\a1111_dump\scripts\" >NUL || exit /b 1

rem CLIP is built from source and needs pkg_resources, which newer setuptools does not have
>"%WORK%\constraints.txt" echo setuptools^<81
set "PIP_CONSTRAINT=%WORK%\constraints.txt"
set "PIP_BUILD_CONSTRAINT=%WORK%\constraints.txt"

set PYTHON=
set GIT=
set "VENV_DIR=%WORK%\venv"
set "TORCH_COMMAND=pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128"
set COMMANDLINE_ARGS=--data-dir "%WORK%" --ckpt-dir "%A1111%\models\Stable-diffusion" --lora-dir "%A1111%\models\Lora" --opt-sdp-no-mem-attention --no-download-sd-model --skip-python-version-check --skip-version-check --autolaunch

cd /d "%A1111%"
call "%A1111%\webui.bat"
