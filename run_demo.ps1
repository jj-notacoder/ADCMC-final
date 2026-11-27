<#
.SYNOPSIS
  One command to set up and run the Plan Desk Assessment demo.

.DESCRIPTION
  Run from any folder:
      powershell -ExecutionPolicy Bypass -File <this folder>\run_demo.ps1

  What it does:
    1. Finds Python 3.11, 3.12 or 3.13 on this computer.
    2. Creates a private Python environment (.venv) in this folder, once.
    3. Installs the exact library versions in requirements.lock, once
       (this is the only step that needs the internet).
    4. Runs the live demonstration on the water-failure plan (PLN-WTR-001),
       or, with -Plan, assesses the plan you name.
    5. Opens the bilingual (English/Arabic) report in your browser.

  Options:
    -Plan <ID>      assess this plan instead of running the demo, e.g. -Plan PLN-HLT-004
    -Version <V>    plan version, needed only when a plan has several (e.g. -Plan PLN-HEAT-002 -Version 1.2)
    -NoOpen         do not open the report in the browser
    -SkipInstall    never run pip (stops if the environment is incomplete)
    -Python <exe>   use this Python to create the environment
#>
param(
    [string]$Plan = "",
    [string]$Version = "",
    [switch]$NoOpen,
    [switch]$SkipInstall,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"

function Stop-Run([string]$Message) {
    Write-Host ""
    Write-Host "Stopped: $Message" -ForegroundColor Red
    exit 1
}

function Get-PyVersion([string[]]$Cmd) {
    try {
        $exe = $Cmd[0]
        $rest = @()
        if ($Cmd.Length -gt 1) { $rest = $Cmd[1..($Cmd.Length - 1)] }
        $out = & $exe @rest -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { return ($out | Select-Object -First 1).Trim() }
    } catch { }
    return $null
}

$Supported = @("3.11", "3.12", "3.13")
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
Write-Host "Plan Desk Assessment - working in $Root"

if (-not (Test-Path (Join-Path $Root "requirements.lock"))) { Stop-Run "requirements.lock is missing from this folder." }
if (-not (Test-Path (Join-Path $Root "Challenge_02_Starter_Pack\rubric\rubric_v1.0.json"))) { Stop-Run "The Challenge_02_Starter_Pack folder (rubric and plans) is missing from this folder." }

# 1-2. Python environment
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (Test-Path $VenvPy) {
    $v = Get-PyVersion @($VenvPy)
    if (-not $v -or ($Supported -notcontains $v)) {
        Stop-Run "The existing .venv uses Python '$v' (need 3.11-3.13). Delete the .venv folder and run this script again."
    }
    Write-Host "Using the existing environment (Python $v)."
} else {
    $candidates = @()
    if ($Python) { $candidates += ,@($Python) }
    $candidates += ,@("py", "-3.13"); $candidates += ,@("py", "-3.12"); $candidates += ,@("py", "-3.11"); $candidates += ,@("python"); $candidates += ,@("python3")
    $chosen = $null
    foreach ($c in $candidates) {
        $v = Get-PyVersion $c
        if ($v -and ($Supported -contains $v)) { $chosen = $c; break }
    }
    if (-not $chosen) { Stop-Run "No suitable Python found. Install Python 3.13 from python.org (tick 'Add to PATH'), or pass -Python <path-to-python.exe>." }
    Write-Host ("Setting up a private Python environment with " + ($chosen -join " ") + " (Python $v) ...")
    $exe = $chosen[0]
    $rest = @()
    if ($chosen.Length -gt 1) { $rest = $chosen[1..($chosen.Length - 1)] }
    & $exe @rest -m venv (Join-Path $Root ".venv")
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) { Stop-Run "Creating the Python environment failed." }
}

# 3. Libraries (only when requirements.lock changed since the last successful install)
$LockHash = (Get-FileHash (Join-Path $Root "requirements.lock") -Algorithm SHA256).Hash
$Marker = Join-Path $Root ".venv\.requirements.lock.sha256"
$Installed = (Test-Path $Marker) -and ((Get-Content $Marker -Raw).Trim() -eq $LockHash)
if (-not $Installed) {
    if ($SkipInstall) { Stop-Run "The libraries are not installed yet and -SkipInstall was given. Run once without -SkipInstall (needs internet)." }
    Write-Host "Installing the libraries (first run only; needs internet, about 3 minutes) ..."
    & $VenvPy -m pip install --disable-pip-version-check -q -r (Join-Path $Root "requirements.lock")
    if ($LASTEXITCODE -ne 0) { Stop-Run "Installing the libraries failed. Check the internet connection, then run this script again." }
    Set-Content -Path $Marker -Value $LockHash -Encoding ascii
} else {
    Write-Host "Libraries already installed."
}

# 4-5. Run
if (-not $Plan) {
    Write-Host ""
    Write-Host "Running the live demonstration on the water-failure plan ..." -ForegroundColor Cyan
    Write-Host ""
    & $VenvPy -m pda demo
    if ($LASTEXITCODE -ne 0) { Stop-Run "The demo failed (exit code $LASTEXITCODE). Run '.venv\Scripts\python -m pda demo' to see the full error." }
    $Report = Join-Path $Root "results\water_plan_demo\PLN-WTR-001.report.html"
    Write-Host ""
    Write-Host "Done. Everything the demo produced is in results\water_plan_demo\" -ForegroundColor Green
    Write-Host "  PLN-WTR-001.scorecard.json   the assessment (every mark, quote and condition)"
    Write-Host "  PLN-WTR-001.report.html      the bilingual report for the reviewer"
    Write-Host "  demo_transcript.txt          what was printed above"
} else {
    Write-Host ""
    Write-Host "Assessing plan $Plan with the trained model ..." -ForegroundColor Cyan
    $scoreArgs = @("-m", "pda", "cpu-score", $Plan)
    if ($Version) { $scoreArgs += @("--version", $Version) }
    & $VenvPy @scoreArgs | Out-Null
    if ($LASTEXITCODE -ne 0) { Stop-Run "Assessing $Plan failed. Check the plan ID and, if the message above lists several versions, add -Version (for example -Version 1.2). For the full error, run '.venv\Scripts\python -m pda cpu-score $Plan' to see the full error." }
    $Record = Get-ChildItem (Join-Path $Root "results\assessments") -Filter "$Plan*.assessment.json" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $Record) { Stop-Run "No assessment file was written for $Plan." }
    & $VenvPy -m pda report $Record.FullName | Out-Null
    if ($LASTEXITCODE -ne 0) { Stop-Run "Writing the report for $Plan failed." }
    $Report = [System.IO.Path]::ChangeExtension($Record.FullName, ".html")
    & $VenvPy -c "import json,sys; r=json.load(open(sys.argv[1],encoding='utf-8')); f=[a['criterion'] for a in r['automatic_fails']]; print(); print('  Plan            ', r['plan_id'], 'version', r['plan_version']); print('  Total score     ', r['total'], 'out of 100'); print('  Proposed verdict', r['verdict_proposed'], '(a person makes the final decision)'); print('  Automatic fails ', ', '.join(f) if f else 'none'); print('  Conditions      ', len(r['conditions'])); print('  Review flags    ', len(r['review_flags']))" $Record.FullName
    Write-Host ""
    Write-Host "Done. Saved in results\assessments\" -ForegroundColor Green
    Write-Host "  $($Record.Name)   the assessment"
    Write-Host "  $([System.IO.Path]::GetFileName($Report))   the bilingual report"
}

if (-not $NoOpen -and (Test-Path $Report)) {
    Write-Host "Opening the report in your browser ..."
    Start-Process $Report
}
exit 0
