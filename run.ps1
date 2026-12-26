# Tests the next model on this PC, or continues an unfinished run.
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
# Options: -Trial (stop after the trial), -Model neutrino-2 or bonsai-2.5, -Fake (no GPU needed)
param(
    [ValidateSet("neutrino-2", "bonsai-2.5")][string]$Model,
    [switch]$Trial,
    [switch]$Fake
)

Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$tools = @(@("git", "Git.Git"), @("uv", "astral-sh.uv"))
foreach ($tool in $tools) {
    if (-not (Get-Command $tool[0] -ErrorAction SilentlyContinue)) {
        Write-Host "$($tool[0]) is missing. Install it with this command, then open a new window and try again:"
        Write-Host "  winget install --id $($tool[1]) -e"
        exit 2
    }
}

uv sync --locked --no-dev
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$options = @("run")
if ($Model) { $options += @("--model", $Model) }
if ($Trial) { $options += "--trial" }
if ($Fake) { $options += "--fake" }
uv run --no-sync eightgig-bench @options
exit $LASTEXITCODE
