# -----------------------------------------------------------------------------
# Swap DV01 MVP - one-command start for Windows (PowerShell).
#
#   powershell -ExecutionPolicy Bypass -File .\run.ps1              set up and start
#   powershell -ExecutionPolicy Bypass -File .\run.ps1 -SetupOnly   set up, then exit
#   powershell -ExecutionPolicy Bypass -File .\run.ps1 -Share       also serve other
#                                   computers on this network, behind an access code
#
# What it does:
#   1. finds Python 3.12 or newer (the "py" launcher or "python");
#   2. creates a private virtual environment in .\.venv if it is missing;
#   3. installs/updates the pinned packages from requirements.txt (only when
#      that file has changed since the last install);
#   4. starts the app on http://localhost:8501 (this computer only).
#
# Optional environment variables: MVP_VENV_DIR, MVP_PYTHON, MVP_PORT, APP_ACCESS_CODE
# (same meaning as in run.sh).
# -----------------------------------------------------------------------------
param([switch]$SetupOnly, [switch]$Share)

$ErrorActionPreference = 'Stop'

# Always work from the folder this script lives in.
Set-Location -Path $PSScriptRoot

$VenvDir = if ($env:MVP_VENV_DIR) { $env:MVP_VENV_DIR } else { Join-Path $PSScriptRoot '.venv' }
$Port    = if ($env:MVP_PORT)     { $env:MVP_PORT }     else { '8501' }

function Say($msg)  { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "`nERROR: $msg" -ForegroundColor Red; exit 1 }

# Runs a native command and stops the script if it fails.
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { Fail "Command failed: $Exe $($Arguments -join ' ')" }
}

# --- 1. Find a suitable Python (3.12+) ---------------------------------------
# Each candidate is an executable plus any leading arguments (for "py -3").
function Test-Python([string[]]$Cmd) {
    try {
        $exe = $Cmd[0]; $pre = @($Cmd | Select-Object -Skip 1)
        & $exe @pre -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

$Python = $null
if ($env:MVP_PYTHON) {
    if (-not (Test-Python @($env:MVP_PYTHON))) { Fail "MVP_PYTHON=$($env:MVP_PYTHON) is not Python 3.12 or newer." }
    $Python = @($env:MVP_PYTHON)
} else {
    foreach ($cand in @(@('py', '-3.13'), @('py', '-3.12'), @('py', '-3'), @('python'), @('python3'))) {
        if ((Get-Command $cand[0] -ErrorAction SilentlyContinue) -and (Test-Python $cand)) { $Python = $cand; break }
    }
}
if (-not $Python) {
    Fail "Python 3.12 or newer was not found.`nInstall it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and run this script again, or use Docker instead (see README.md)."
}

# --- 2. Create the virtual environment if missing ----------------------------
$VPy = Join-Path $VenvDir 'Scripts\python.exe'
if (-not (Test-Path $VPy)) {
    Say "Creating a private Python environment in $VenvDir (first run only)"
    $pyExe = $Python[0]; $pyPre = @($Python | Select-Object -Skip 1)
    Invoke-Checked $pyExe ($pyPre + @('-m', 'venv', $VenvDir))
}

# --- 3. Install packages when requirements.txt has changed -------------------
$Stamp = Join-Path $VenvDir '.requirements.installed'
$needInstall = $true
if (Test-Path $Stamp) {
    $needInstall = (Get-FileHash requirements.txt).Hash -ne (Get-FileHash $Stamp).Hash
}
if ($needInstall) {
    Say 'Installing packages (first run takes a few minutes)'
    Invoke-Checked $VPy @('-m', 'pip', 'install', '--disable-pip-version-check', '--upgrade', 'pip')
    Invoke-Checked $VPy @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', 'requirements.txt')
    Copy-Item requirements.txt $Stamp -Force
} else {
    Say 'Packages already installed'
}

if ($SetupOnly) {
    Say "Setup complete. Start the app with .\run.ps1"
    exit 0
}

# --- 4. Start the app --------------------------------------------------------
if (-not (Test-Path 'web\server.py')) { Fail 'web\server.py not found - is this the complete mvp folder?' }

$Url = "http://localhost:$Port"
Say "Starting the app at $Url  (press Ctrl+C to stop)"

# Open the browser once the app answers its health check (gives up after 60 s).
Start-Job -ArgumentList $Url -ScriptBlock {
    param($u)
    for ($i = 0; $i -lt 60; $i++) {
        try {
            Invoke-WebRequest -Uri "$u/healthz" -UseBasicParsing -TimeoutSec 1 | Out-Null
            Start-Process $u
            return
        } catch { Start-Sleep -Seconds 1 }
    }
} | Out-Null

if (-not $Share) {
    # 127.0.0.1: only this computer can reach the app.
    & $VPy -m uvicorn web.server:app --host 127.0.0.1 --port $Port
    exit $LASTEXITCODE
}

# --- Sharing: every network address, behind an access code -----------------
if (-not $env:APP_ACCESS_CODE) {
    # 8 letters/digits without look-alikes (0/O, 1/l/I), shown as xxxx-xxxx
    $env:APP_ACCESS_CODE = & $VPy -c 'import secrets; a="abcdefghjkmnpqrstuvwxyz23456789"; c="".join(secrets.choice(a) for _ in range(8)); print(c[:4]+"-"+c[4:])'
}
$Addrs = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } |
    ForEach-Object { $_.IPAddress })
Say 'Sharing on this network. Send people this link and code:'
if ($Addrs.Count -eq 0) { Write-Host "      http://<this computer's IP address>:$Port" }
foreach ($ip in $Addrs) { Write-Host "      http://${ip}:$Port" }
Write-Host "      access code: $($env:APP_ACCESS_CODE)   (any user name)"
Write-Host '   The app stops when this window is closed or this computer sleeps.'
Write-Host '   If Windows Firewall asks, allow Python on Private networks.'
& $VPy -m uvicorn web.server:app --host 0.0.0.0 --port $Port
exit $LASTEXITCODE
