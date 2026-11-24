# Cloud recorder on Azure for Students

Why: the laptop can't stay on 24/7, and the C: drive has ~9 GB free (recording uses ~0.5 GB/day).
Azure for Students needs a college email, no card. When the credit runs out, resources stop;
nothing can be charged.

## 1. Sign up (you)
1. Go to https://azure.microsoft.com/free/students and sign in or create a Microsoft account with
   your **college email**. Verify with the code sent to that email (you may also be asked for a phone number).
2. When the portal (https://portal.azure.com) opens, check that you have a subscription named
   "Azure for Students".

## 2. Create the VM (you, in the portal: Virtual machines → Create → Azure virtual machine)
| Field | Value |
|---|---|
| Resource group | new: `triage` |
| Virtual machine name | `triage-recorder` |
| Region | **(Asia Pacific) Central India** (or South India). **Not a US region.** Binance blocks US IPs. |
| Image | **Ubuntu Server 24.04 LTS** (x64) |
| Size | **Standard_B1s** (1 vCPU, 1 GiB) is enough; if not offered, B1ms or B2ats_v2 |
| Authentication | **SSH public key** |
| Username | `azureuser` |
| SSH public key source | **Use existing public key**; paste the line from `C:\Users\Nandini\.ssh\triage_vm.pub` (starts with `ssh-ed25519`) |
| Inbound ports | Allow selected: **SSH (22)** only |
| Disks tab | OS disk 30 GiB Standard SSD is plenty (~10 GB needed until the finals) |
| Management tab | **Auto-shutdown: OFF** |

Review + create → Create. When it's done, copy the **Public IP address** and send it to Claude.

## 3. Deploy (one command, from the project folder)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\vm\deploy.ps1 -Ip <PUBLIC_IP>
```
This copies the code, checks Binance is reachable from the VM, installs Python packages and starts
the `triage-recorder` service (it restarts on crash and on reboot).

## 4. Day to day
```powershell
.\.venv\Scripts\python scripts\pull_from_vm.py --ip <PUBLIC_IP> --status    # is it recording?
.\.venv\Scripts\python scripts\pull_from_vm.py --ip <PUBLIC_IP>             # copy new data to data\raw_vm
.\.venv\Scripts\python -m triage.inspect_raw --raw-dir data/raw_vm --json data/raw_vm/inventory.json
```
Keep the laptop recorder for the Dec 9–10 FOMC + CPI window as a backup (two independent copies).
