# Two-stage overnight PPO training + phone dashboard (Windows mirror of run_overnight.sh).
# Launch detached: scripts\launch_overnight.bat
# Or run in this console: powershell -ExecutionPolicy Bypass -File scripts\run_overnight.ps1
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = Join-Path $Root "python"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
# Windows has no Unix domain sockets; workers talk over loopback TCP.
$env:KART_WORKER_TRANSPORT = "tcp"

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Error "missing $Py; create the venv first (see README)"
    exit 1
}
New-Item -ItemType Directory -Force -Path (Join-Path $Root "logs"),
    (Join-Path $Root "exports"), (Join-Path $Root "runs") | Out-Null

$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
if ($env:RUN_BASE) { $Base = $env:RUN_BASE } else { $Base = Join-Path $Root "runs\overnight-$Stamp" }
New-Item -ItemType Directory -Force -Path $Base | Out-Null
Set-Content -Path (Join-Path $Root "runs\current-run.txt") -Value $Base
Set-Content -Path (Join-Path $Root "logs\overnight.pid") -Value $PID

if ($env:STAGE1_HOURS) { $Stage1Hours = $env:STAGE1_HOURS } else { $Stage1Hours = "1.5" }
if ($env:STAGE2_HOURS) { $Stage2Hours = $env:STAGE2_HOURS } else { $Stage2Hours = "8" }
if ($env:WORKERS) { $Workers = $env:WORKERS } else { $Workers = "4" }
if ($env:ENVS) { $Envs = $env:ENVS } else { $Envs = "3" }
if ($env:ROLLOUT) { $Rollout = $env:ROLLOUT } else { $Rollout = "256" }
if ($env:EVAL_INTERVAL) { $EvalInterval = $env:EVAL_INTERVAL } else { $EvalInterval = "480" }
if ($env:DASHBOARD_PORT) { $DashboardPort = $env:DASHBOARD_PORT } else { $DashboardPort = "8791" }

function Log($Message) {
    Write-Host ("[overnight {0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message)
}

# ---------------------------------------------------------------- dashboard
$DashPidFile = Join-Path $Root "logs\dashboard.pid"
$dashboardRunning = $false
if (Test-Path $DashPidFile) {
    $oldPid = Get-Content $DashPidFile -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($oldPid -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        $dashboardRunning = $true
        Log "dashboard already running pid $oldPid"
    }
}
if (-not $dashboardRunning) {
    $dash = Start-Process -FilePath $Py `
        -ArgumentList @("-m", "kartrl.dashboard", "--port", $DashboardPort) `
        -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $Root "logs\dashboard.log") `
        -RedirectStandardError (Join-Path $Root "logs\dashboard.err.log")
    Set-Content -Path $DashPidFile -Value $dash.Id
    Log "dashboard pid $($dash.Id) on port $DashboardPort"
}

$Common = @("--workers", $Workers, "--envs-per-worker", $Envs, "--rollout", $Rollout,
    "--threads", "1", "--device", "cpu", "--eval-interval", $EvalInterval,
    "--checkpoint-every", "50")

# ------------------------------------------------------------------ stage 1
$Run1 = Join-Path $Base "stage1"
New-Item -ItemType Directory -Force -Path $Run1 | Out-Null
$Resume1 = @()
if (Test-Path (Join-Path $Run1 "ckpt.pt")) { $Resume1 = @("--resume", (Join-Path $Run1 "ckpt.pt")) }
Log "stage 1 start: ${Stage1Hours}h $(if ($Resume1.Count) { 'resume' } else { 'fresh' })"
& $Py -m kartrl.train --stage 1 --hours $Stage1Hours @Common --run-dir $Run1 @Resume1 *>> (Join-Path $Base "stage1.log")
Log "stage 1 exited rc=$LASTEXITCODE"

# ------------------------------------------------------------------ stage 2
$Run2 = Join-Path $Base "stage2"
New-Item -ItemType Directory -Force -Path $Run2 | Out-Null
$Start2 = @()
if (Test-Path (Join-Path $Run2 "ckpt.pt")) {
    $Start2 = @("--resume", (Join-Path $Run2 "ckpt.pt"))
    $Mode2 = "resume"
} elseif (Test-Path (Join-Path $Run1 "best.pt")) {
    $Start2 = @("--init", (Join-Path $Run1 "best.pt"))
    $Mode2 = "init=best"
} elseif (Test-Path (Join-Path $Run1 "ckpt.pt")) {
    $Start2 = @("--init", (Join-Path $Run1 "ckpt.pt"))
    $Mode2 = "init=ckpt"
} else {
    $Mode2 = "none"
}
Log "stage 2 start: ${Stage2Hours}h $Mode2"
& $Py -m kartrl.train --stage 2 --hours $Stage2Hours @Common --run-dir $Run2 @Start2 *>> (Join-Path $Base "stage2.log")
Log "stage 2 exited rc=$LASTEXITCODE"
Log "done. run dir: $Base"
