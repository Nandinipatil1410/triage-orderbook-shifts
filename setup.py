"""Copies the demo's models, calibration, recordings and dashboards into the package while it is built.

Everything else is in pyproject.toml. The files stay in one place in the repository; only the built
wheel carries them, under triage/assets/ with the same relative paths (see triage/paths.py).
"""
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
RUNS = ("cpi_2026-12-10_champ1201", "cpi_2026-11-10", "fomc_2026-12-09")
ASSETS = [
    "config/default.yaml",
    "results/models/lgbm_2026-11-01.txt",
    "results/models/lgbm_2026-12-01.txt",
    "results/models/v4/lgbm_stressed_tardis_2025-12-01_2026-02-01.txt",
    "results/models/v4/lgbm_stressed_tardis_2025-12-01_2026-02-01_prior.npy",
    "results/demo/calib_2026-11-01.npz",
    "results/demo/calib_2026-12-01.npz",
    *(f"results/v4/sacred/binance_logs/{r}/triage_v4_combined_events.json" for r in RUNS),
    *(f"data/demo/story_{n}.npz" for n in ("cpi", "cpi-nov", "fomc")),
    *(f"data/demo/raw_{n}.jsonl.gz" for n in ("fomc", "quiet")),
]


class BuildWithAssets(build_py):
    def run(self):
        super().run()
        if getattr(self, "editable_mode", False):
            return                                   # `pip install -e .` reads the repository directly
        pages = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "results/dashboard").glob("*.html"))
        missing = [a for a in ASSETS if not (ROOT / a).exists()]
        if missing:
            raise SystemExit("These demo files are missing: " + ", ".join(missing)
                             + "\nBuild them first with: python -m triage.demo_assets")
        out = Path(self.build_lib) / "triage" / "assets"
        shutil.rmtree(out, ignore_errors=True)
        for a in ASSETS + pages:
            (out / a).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / a, out / a)


setup(cmdclass={"build_py": BuildWithAssets})
