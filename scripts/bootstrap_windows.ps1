<#
.SYNOPSIS
  Thin native Windows PowerShell wrapper for `roblox-animation` cross-platform bootstrap & skill install.
.EXAMPLE
  .\scripts\bootstrap_windows.ps1 -Command status
  .\scripts\bootstrap_windows.ps1 -Command install -Agent both -DryRun
  .\scripts\bootstrap_windows.ps1 -Command install -Agent both -WithAudioSync -MemeZip "C:\path\roblox_viral_meme_sounds.zip"
#>
param(
  [ValidateSet("plan", "install", "repair", "status", "audit", "export-manifest", "import-manifest", "resume")]
  [string]$Command = "status",
  [ValidateSet("antigravity", "codex", "both")]
  [string]$Agent = "both",
  [string]$RuntimeRoot = "",
  [string]$MemeZip = "",
  [string]$Manifest = "",
  [switch]$DryRun,
  [switch]$Offline,
  [switch]$Repair,
  [switch]$WithAudioSync
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $Py) {
  $Py = (Get-Command py -ErrorAction SilentlyContinue).Source
}
if (-not $Py) {
  throw "Python 3.11+ not found on PATH. Install Python 3.12 first."
}

$cliArgs = @((Join-Path $PSScriptRoot "bootstrap_runtime.py"), $Command, "--agent", $Agent, "--repo-root", $RepoRoot)
if ($RuntimeRoot) { $cliArgs += @("--runtime-root", $RuntimeRoot) }
if ($MemeZip) { $cliArgs += @("--meme-zip", $MemeZip) }
if ($Manifest) { $cliArgs += @("--manifest", $Manifest) }
if ($DryRun) { $cliArgs += "--dry-run" }
if ($Offline) { $cliArgs += "--offline" }
if ($Repair) { $cliArgs += "--repair" }
if ($WithAudioSync) { $cliArgs += "--with-audio-sync" }

& $Py @cliArgs
exit $LASTEXITCODE
