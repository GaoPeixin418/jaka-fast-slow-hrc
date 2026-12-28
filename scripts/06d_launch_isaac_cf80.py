"""Headless Isaac Sim launcher for P0-3a (80 Counterfactual Anti-Shortcut 3D clips)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(r"D:\jaka_vla_paper")
CACHE = ROOT / "runtime_cache_headless"
CACHE.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env["OMNI_USER_DATA_DIR"] = str(CACHE / "data")
env["OMNI_USER_CACHE_DIR"] = str(CACHE / "cache")
env["OMNI_USER_LOGS_DIR"] = str(CACHE / "logs")
env["LOCALAPPDATA"] = str(CACHE / "localappdata")

cmd = [r"D:\isaacsim\python.bat", str(ROOT / "scripts" / "06d_isaac_render_counterfactual_80.py")]
print("[LAUNCHER-CF80] Launching headless Isaac Sim for 80 counterfactual clips...", flush=True)
p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
print(f"[LAUNCHER-CF80] Exit code: {p.returncode}", flush=True)
for line in (p.stdout or "").splitlines()[-25:]:
    print(line, flush=True)
if p.returncode != 0:
    print("--- STDERR ---", flush=True)
    print((p.stderr or "")[-1200:], flush=True)
raise SystemExit(p.returncode)
