# Copy the recorder to the cloud VM and (re)start it as a service.
#   powershell -ExecutionPolicy Bypass -File scripts\vm\deploy.ps1 -Ip 20.1.2.3
# Re-running it redeploys the current code (the recorder restarts = new session).
param(
    [Parameter(Mandatory = $true)][string]$Ip,
    [string]$User = "azureuser",
    [string]$Key = "$HOME\.ssh\triage_vm"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent)

$bundle = Join-Path $env:TEMP "triage_bundle.tgz"
tar -czf $bundle triage config scripts/vm requirements-recorder.txt
if ($LASTEXITCODE -ne 0) { throw "tar failed" }

$opts = @("-i", $Key, "-o", "StrictHostKeyChecking=accept-new")
scp @opts $bundle "${User}@${Ip}:/tmp/triage_bundle.tgz"
if ($LASTEXITCODE -ne 0) { throw "scp failed (check IP, user, key, and that port 22 is open)" }

$remote = "mkdir -p ~/triage && tar -xzf /tmp/triage_bundle.tgz -C ~/triage && " +
          "sed -i 's/\r$//' ~/triage/scripts/vm/setup.sh ~/triage/scripts/vm/triage-recorder.service && " +
          "bash ~/triage/scripts/vm/setup.sh"
ssh @opts "${User}@${Ip}" $remote
if ($LASTEXITCODE -ne 0) { throw "remote setup failed (see output above)" }
Write-Host "Deployed. Pull data with: .\.venv\Scripts\python scripts\pull_from_vm.py --ip $Ip"
