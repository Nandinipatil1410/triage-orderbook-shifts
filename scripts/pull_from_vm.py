"""Copy new/changed recording parts from the cloud VM to data/raw_vm on this laptop.

    .venv\\Scripts\\python scripts\\pull_from_vm.py --ip 20.1.2.3            # pull + status
    .venv\\Scripts\\python scripts\\pull_from_vm.py --ip 20.1.2.3 --status   # status only
    .venv\\Scripts\\python scripts\\pull_from_vm.py --ip 20.1.2.3 --delete-remote-older-than 3

A file is copied when it is missing locally or its size differs (the part being
written right now is re-copied on the next pull). Transfer is one tar stream over ssh.
--delete-remote-older-than N frees VM disk: removes remote parts older than N days
ONLY if the local copy has the same size.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path


def ssh_base(a) -> list[str]:
    return ["ssh", "-i", a.key, "-o", "StrictHostKeyChecking=accept-new",
            "-o", "BatchMode=yes", f"{a.user}@{a.ip}"]


def run_remote(a, cmd: str) -> str:
    r = subprocess.run(ssh_base(a) + [cmd], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ssh failed: {r.stderr.strip()}")
    return r.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", required=True)
    ap.add_argument("--user", default="azureuser")
    ap.add_argument("--key", default=str(Path.home() / ".ssh" / "triage_vm"))
    ap.add_argument("--remote-dir", default="triage/data/raw")
    ap.add_argument("--local-dir", default="data/raw_vm")
    ap.add_argument("--status", action="store_true", help="only show VM recorder status")
    ap.add_argument("--delete-remote-older-than", type=float, default=None, metavar="DAYS")
    a = ap.parse_args()

    status = run_remote(a, f"cat {a.remote_dir}/status.json; echo; "
                           f"systemctl is-active triage-recorder; df -h ~ | tail -1")
    print(status)
    if a.status:
        return

    listing = run_remote(a, f"cd {a.remote_dir} && find . -name '*.jsonl.gz' -printf '%P %s %T@\\n'")
    local = Path(a.local_dir)
    want, remote = [], []
    for line in listing.split("\n"):
        if not line.strip():
            continue
        rel, size, mtime = line.rsplit(" ", 2)
        remote.append((rel, int(size), float(mtime)))
        lp = local / rel
        if not lp.exists() or lp.stat().st_size != int(size):
            want.append(rel)
    print(f"remote parts: {len(remote)}; to copy: {len(want)}")

    if want:
        local.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(ssh_base(a) + [f"cd {a.remote_dir} && tar -cf - " + " ".join(want)],
                                stdout=subprocess.PIPE)
        n = 0
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for m in tf:
                tf.extract(m, local, filter="data")
                n += 1
        proc.wait()
        print(f"copied {n} files into {local}")

    if a.delete_remote_older_than is not None:
        import time
        cutoff = time.time() - a.delete_remote_older_than * 86400
        doomed = [rel for rel, size, mt in remote
                  if mt < cutoff and (local / rel).exists() and (local / rel).stat().st_size == size]
        if doomed:
            run_remote(a, f"cd {a.remote_dir} && rm -f " + " ".join(doomed))
        print(f"deleted {len(doomed)} remote parts older than {a.delete_remote_older_than} days "
              f"(local copies verified by size)")


if __name__ == "__main__":
    main()
