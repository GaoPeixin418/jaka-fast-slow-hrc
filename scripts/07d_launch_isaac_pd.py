"""Headless Isaac Sim launcher for R21/R22 Pure-PD PhysX 12-Episode Verification."""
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

cmd = [r"D:\isaacsim\python.bat", str(ROOT / "scripts" / "07d_isaac_pure_pd_physx_closed_loop.py")]
print("[LAUNCHER-PD12] Launching headless Isaac Sim Pure-PD PhysX 12-episode audit...", flush=True)
p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
print(f"[LAUNCHER-PD12] Exit code: {p.returncode}", flush=True)
for line in (p.stdout or "").splitlines()[-35:]:
    print(line, flush=True)
if p.stderr:
    print("--- STDERR (tail) ---", flush=True)
    print((p.stderr or "")[-2000:], flush=True)
raise SystemExit(p.returncode)
