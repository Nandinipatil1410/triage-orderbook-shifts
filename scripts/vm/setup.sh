#!/usr/bin/env bash
# Runs ON the cloud VM (Ubuntu 22.04/24.04). Safe to run again (redeploy).
# Installs the recorder as a systemd service: starts on boot, restarts on crash,
# and SIGTERM on stop/shutdown closes the current file cleanly.
set -euo pipefail
APP="$HOME/triage"
cd "$APP"

echo "== packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip chrony curl >/dev/null

echo "== can this VM reach Binance futures? (Binance blocks some countries' IPs)"
if ! curl -sf -m 10 https://fapi.binance.com/fapi/v1/time; then
  echo; echo "ERROR: Binance futures API not reachable from this VM:"
  curl -s -m 10 https://fapi.binance.com/fapi/v1/time || true
  exit 1
fi
echo

echo "== python env"
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-recorder.txt
.venv/bin/python -c "import triage.recorder; print('recorder imports OK')"

echo "== systemd service"
sed "s#__USER__#$USER#g; s#__APP__#$APP#g" scripts/vm/triage-recorder.service \
  | sudo tee /etc/systemd/system/triage-recorder.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable triage-recorder >/dev/null
sudo systemctl restart triage-recorder

echo "== waiting 20 s for the first status..."
sleep 20
systemctl --no-pager --lines=0 status triage-recorder | head -4
cat data/raw/status.json
echo; echo "Disk:"; df -h "$APP" | tail -1
