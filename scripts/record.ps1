# Run the live recorder on Windows with auto-restart, keeping the PC awake.
#   powershell -ExecutionPolicy Bypass -File scripts\record.ps1
# Stop with Ctrl+C. Each restart is a new session with its own files.
# NOTE: closing the laptop lid may still sleep the PC depending on power settings
# (Settings > System > Power > Lid close action = "Do nothing" while plugged in).
param([string]$Config = "config/default.yaml")
Set-Location (Split-Path $PSScriptRoot -Parent)

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep while this script runs
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

while ($true) {
    & .\.venv\Scripts\python.exe -m triage.recorder --config $Config
    if ($LASTEXITCODE -eq 0) { Write-Host "recorder exited cleanly"; break }
    Write-Host "recorder crashed (exit $LASTEXITCODE); restarting in 5 s..."
    Start-Sleep -Seconds 5
}
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
