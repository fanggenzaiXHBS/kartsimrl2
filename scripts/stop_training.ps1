# Stop overnight training and the dashboard started by run_overnight.ps1 (Windows).
# Physics workers exit on their own when the trainer's socket closes.
$Root = Split-Path -Parent $PSScriptRoot

# Stop the wrapper first so it does not roll on into stage 2.
Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match "run_overnight\.ps1" } |
    ForEach-Object {
        Write-Host ("stop wrapper pid {0}" -f $_.ProcessId)
        Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
    }
Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match "kartrl\.(train|dashboard)" } |
    ForEach-Object {
        Write-Host ("stop pid {0}: {1}" -f $_.ProcessId, $_.CommandLine)
        Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
    }
foreach ($name in @("overnight", "dashboard")) {
    $file = Join-Path $Root "logs\$name.pid"
    if (Test-Path $file) { Remove-Item $file -ErrorAction SilentlyContinue }
}
Write-Host "stopped."
