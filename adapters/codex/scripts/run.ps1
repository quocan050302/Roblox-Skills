# Codex Native Windows PowerShell Adapter Wrapper — delegates to canonical scripts\run.py
$ErrorActionPreference = "Stop"
$SkillRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:BLOX_ADAPTER = "codex"
if (-not $env:HF_HUB_DISABLE_XET) { $env:HF_HUB_DISABLE_XET = "1" }
if (-not $env:HF_HUB_DISABLE_SYMLINKS_WARNING) { $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1" }
if (-not $env:BLOX_PROCS) { $env:BLOX_PROCS = "1" }
if (-not $env:BLOX_POST_PROCS) { $env:BLOX_POST_PROCS = "2" }
if (-not $env:BLOX_CAPTIONS) { $env:BLOX_CAPTIONS = "0" }
if (-not $env:BLOX_BRANDING) { $env:BLOX_BRANDING = "0" }
$PyExe = Join-Path $SkillRoot "runtime\venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) { $PyExe = "python" }
& $PyExe (Join-Path $SkillRoot "scripts\run.py") @args
exit $LASTEXITCODE
