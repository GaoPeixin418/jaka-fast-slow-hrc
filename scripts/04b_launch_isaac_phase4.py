"""Isolated-cache launcher for Phase 4b Real Isaac Sim 3D (240-clip VLM benchmark + 4 flagship moving-conveyor demos)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\jaka_vla_paper")
OUT_DIR = ROOT / "experiments" / "phase4_vlm_benchmark"
CACHE_DIR = ROOT / "runtime_cache_headless"


def write_phase4_gui_launcher() -> None:
    bat = ROOT / "viewer" / "启动阶段4传送带共享区实时3D演示.cmd"
    bat.write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "setlocal\r\n"
        "set \"PYTHONPATH=\"\r\n"
        "set \"PYTHONHOME=\"\r\n"
        "set \"CACHE=D:\\jaka_vla_paper\\runtime_cache\"\r\n"
        "for %%D in (LocalAppData RoamingAppData Temp OptixCache CudaCache NvShaderCache) do mkdir \"%CACHE%\\%%D\" >nul 2>nul\r\n"
        "set \"LOCALAPPDATA=%CACHE%\\LocalAppData\"\r\n"
        "set \"APPDATA=%CACHE%\\RoamingAppData\"\r\n"
        "set \"TEMP=%CACHE%\\Temp\"\r\n"
        "set \"TMP=%CACHE%\\Temp\"\r\n"
        "set \"OPTIX_CACHE_PATH=%CACHE%\\OptixCache\"\r\n"
        "set \"CUDA_CACHE_PATH=%CACHE%\\CudaCache\"\r\n"
        "set \"NV_SHADER_DISK_CACHE_PATH=%CACHE%\\NvShaderCache\"\r\n"
        "echo [INFO] 启动真实 Isaac Sim 3D 实时演示：运动传送带 + 共享放置区 + 人机协作抓放 + 控制台慢系统思考流...\r\n"
        "call \"D:\\isaacsim\\python.bat\" -u \"D:\\jaka_vla_paper\\scripts\\04b_isaac_render_240_and_demo.py\" --mode gui\r\n"
        "pause\r\n",
        encoding="utf-8",
    )


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "collect_and_demo"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_phase4_gui_launcher()

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    for key, sub in [
        ("LOCALAPPDATA", "LocalAppData"),
        ("APPDATA", "RoamingAppData"),
        ("TEMP", "Temp"),
        ("TMP", "Temp"),
        ("OPTIX_CACHE_PATH", "OptixCache"),
        ("CUDA_CACHE_PATH", "CudaCache"),
        ("NV_SHADER_DISK_CACHE_PATH", "NvShaderCache"),
    ]:
        p = CACHE_DIR / sub
        p.mkdir(parents=True, exist_ok=True)
        env[key] = str(p)

    log_path = OUT_DIR / f"isaac_{mode}.log"
    print(f"[LAUNCHER-4B] Launching Isaac Sim (--mode {mode})...", flush=True)
    with log_path.open("wb") as log:
        res = subprocess.run(
            [
                os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"),
                "/d", "/c",
                r"D:\isaacsim\python.bat", "-u",
                str(ROOT / "scripts" / "04b_isaac_render_240_and_demo.py"),
                "--mode", mode,
            ],
            cwd=str(ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=1200,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    print(f"[LAUNCHER-4B] Exit code: {res.returncode}", flush=True)
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    for line in txt.splitlines():
        if any(tag in line for tag in ["[ISAAC-", "Traceback", "Error", "Exception"]):
            print(line, flush=True)
    if res.returncode != 0:
        print("--- LOG TAIL ---")
        print(txt[-2500:])
        raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
