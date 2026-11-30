@echo off
REM Codex Native Windows Adapter Wrapper — delegates to canonical scripts\run.py
REM Preserves clean production defaults (captions OFF, branding OFF) matching macOS run.sh.
setlocal
set "SKILL_ROOT=%~dp0.."
set "BLOX_ADAPTER=codex"
if not defined HF_HUB_DISABLE_XET set "HF_HUB_DISABLE_XET=1"
if not defined HF_HUB_DISABLE_SYMLINKS_WARNING set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
if not defined BLOX_PROCS set "BLOX_PROCS=1"
if not defined BLOX_POST_PROCS set "BLOX_POST_PROCS=2"
if not defined BLOX_CAPTIONS set "BLOX_CAPTIONS=0"
if not defined BLOX_BRANDING set "BLOX_BRANDING=0"
set "PY_EXE=%SKILL_ROOT%\runtime\venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
"%PY_EXE%" "%SKILL_ROOT%\scripts\run.py" %*
exit /b %ERRORLEVEL%
