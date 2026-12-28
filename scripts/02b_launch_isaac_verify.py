"""Isolated-cache launcher for Phase 2.5 Real Isaac Sim 3D Verification + HTML 3D Viewer builder."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(r"D:\jaka_vla_paper")
OUT_DIR = ROOT / "experiments" / "phase2_5_real_isaac"
CACHE_DIR = ROOT / "runtime_cache"


def build_real_3d_viewer(report_path: Path, out_html: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    # Use relative image path from D:\jaka_vla_paper\viewer\ -> ../experiments/phase2_5_real_isaac/images/
    payload = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>阶段2.5：真实 Isaac Sim 3D 闭环验证与渲染回放</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ background: #1e293b; padding: 14px 20px; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; }}
  h1 {{ margin: 0; font-size: 18px; }}
  .badge {{ background: #065f46; color: #a7f3d0; padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 14px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 14px; }}
  h2 {{ margin: 0 0 10px; font-size: 15px; color: #93c5fd; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
  button {{ background: #2563eb; color: #fff; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  button.tab {{ background: #0f172a; border: 1px solid #334155; color: #e2e8f0; }}
  button.tab.active {{ background: #0c4a6e; border-color: #38bdf8; }}
  .dual {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 900px) {{ .dual {{ grid-template-columns: 1fr; }} }}
  img.frame {{ width: 100%; border-radius: 8px; border: 1px solid #334155; background: #000; display: block; }}
  .meta {{ font-size: 12px; color: #cbd5e1; margin-top: 6px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px; }}
  .controls {{ display: flex; align-items: center; gap: 10px; margin-top: 10px; }}
  input[type=range] {{ flex: 1; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 6px 8px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #94a3b8; }}
  .good {{ color: #86efac; font-weight: 700; }}
  .events {{ max-height: 140px; overflow-y: auto; background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 8px; font-size: 12px; margin-top: 8px; }}
</style>
</head>
<body>
<header>
  <h1>阶段 2.5：真实 Isaac Sim 3D（JAKA USD + PhysX + RTX 相机）闭环验证回放</h1>
  <span class="badge">真实 Isaac Sim PhysX 闭环 · 零碰撞</span>
</header>
<div class="wrap">
  <div class="card">
    <h2>一、真实 Isaac Sim 3D 同种子双屏对照：纯 IK+Safety vs 本文 IK+Residual PPO v2+Safety</h2>
    <table id="rlTable"></table>
    <div class="tabs" id="rlTabs" style="margin-top:10px;"></div>
    <div class="dual">
      <div>
        <div style="font-weight:700;font-size:13px;margin-bottom:4px;color:#cbd5e1;">左：纯 IK + Safety 基线（真实 Isaac RTX 渲染）</div>
        <img id="imgBase" class="frame"/>
        <div class="meta" id="metaBase"></div>
      </div>
      <div>
        <div style="font-weight:700;font-size:13px;margin-bottom:4px;color:#38bdf8;">右：IK + Residual PPO v2 + Safety（真实 Isaac RTX 渲染）</div>
        <img id="imgOurs" class="frame"/>
        <div class="meta" id="metaOurs"></div>
      </div>
    </div>
    <div class="controls">
      <button id="playRl">播放 / 暂停</button>
      <button id="prevRl" class="tab">上一帧</button>
      <button id="nextRl" class="tab">下一帧</button>
      <select id="spdRl" style="background:#0f172a;color:#e2e8f0;border:1px solid #334155;padding:5px 8px;border-radius:6px;">
        <option value="800">0.3× 慢速</option>
        <option value="500" selected>0.5× 舒适</option>
        <option value="270">1.0× 实时</option>
      </select>
      <input type="range" id="slRl" min="0" max="1" value="0"/>
      <span id="tRl" style="min-width:80px;">t=0.00s</span>
    </div>
  </div>

  <div class="card">
    <h2>二、真实 Isaac Sim 3D 双球协作人工拿走与取消闭环演示（含 Residual PPO v2 + TargetLedger）</h2>
    <table id="colTable"></table>
    <div class="tabs" id="colTabs" style="margin-top:10px;"></div>
    <div class="dual">
      <div>
        <img id="imgCol" class="frame"/>
        <div class="meta" id="metaCol"></div>
        <div class="controls">
          <button id="playCol">播放 / 暂停</button>
          <button id="prevCol" class="tab">上一帧</button>
          <button id="nextCol" class="tab">下一帧</button>
          <select id="spdCol" style="background:#0f172a;color:#e2e8f0;border:1px solid #334155;padding:5px 8px;border-radius:6px;">
            <option value="800">0.3× 慢速</option>
            <option value="500" selected>0.5× 舒适</option>
            <option value="270">1.0× 实时</option>
          </select>
          <input type="range" id="slCol" min="0" max="1" value="0"/>
          <span id="tCol" style="min-width:80px;">t=0.00s</span>
        </div>
      </div>
      <div>
        <div class="events" id="evCol" style="max-height:360px;"></div>
      </div>
    </div>
  </div>
</div>
<script>
const R = {payload};
const IMG_PREFIX = '../experiments/phase2_5_real_isaac/images/';

// Table 1: Paired RL
let t1 = '<tr><th>场景 / Seed</th><th>成功(基→本)</th><th>碰撞</th><th>最小净空(基/本)</th><th>最小自间距(基/本)</th><th>安全干预(基→本)</th><th>主动外撤(基→本)</th><th>Jerk(基→本)</th><th>PhysX关节误差</th></tr>';
R.paired_rl.forEach(p => {{
  const b = p.base, o = p.ours;
  t1 += `<tr><td><b>${{p.profile}}</b> (${{p.seed}})</td><td>${{b.success?'成功':'超时'}} → <span class="good">${{o.success?'成功':'超时'}}</span></td><td>${{b.collision}}/${{o.collision}}</td><td>${{b.min_human_clearance_m}} / ${{o.min_human_clearance_m}} m</td><td>${{b.min_self_clearance_m}} / ${{o.min_self_clearance_m}} m</td><td>${{b.shield_steps}} → <span class="good">${{o.shield_steps}}</span></td><td>${{b.retreat_steps}} → <span class="good">${{o.retreat_steps}}</span></td><td>${{b.mean_jerk}} → <span class="good">${{o.mean_jerk}}</span></td><td>${{o.max_physx_joint_err_rad}} rad</td></tr>`;
}});
document.getElementById('rlTable').innerHTML = t1;

let rlIdx = 0, rlF = 0, rlPlay = true;
const rlTabs = document.getElementById('rlTabs');
R.paired_rl.forEach((p, i) => {{
  const btn = document.createElement('button');
  btn.className = 'tab' + (i===0?' active':'');
  btn.textContent = `${{p.profile}} seed=${{p.seed}}`;
  btn.onclick = () => {{ rlIdx=i; rlF=0; rlTabs.querySelectorAll('.tab').forEach((x,j)=>x.classList.toggle('active',j===i)); syncRl(); drawRl(); }};
  rlTabs.appendChild(btn);
}});
const slRl = document.getElementById('slRl');
slRl.oninput = () => {{ rlF = +slRl.value; drawRl(); }};
document.getElementById('playRl').onclick = () => {{ rlPlay = !rlPlay; }};
function syncRl() {{
  const p = R.paired_rl[rlIdx];
  slRl.max = Math.max(p.base.frames.length, p.ours.frames.length) - 1;
}}
function drawRl() {{
  const p = R.paired_rl[rlIdx];
  const fb = p.base.frames[Math.min(rlF, p.base.frames.length-1)];
  const fo = p.ours.frames[Math.min(rlF, p.ours.frames.length-1)];
  slRl.value = rlF;
  document.getElementById('tRl').textContent = `t=${{Math.max(fb.t, fo.t).toFixed(2)}}s`;
  document.getElementById('imgBase').src = IMG_PREFIX + fb.img;
  document.getElementById('imgOurs').src = IMG_PREFIX + fo.img;
  document.getElementById('metaBase').innerHTML = `<span>阶段:${{fb.stage}} | 干预:${{fb.intervention}}</span><span>净空:${{fb.h_clear}}m | 自间距:${{fb.s_clear}}m</span>`;
  document.getElementById('metaOurs').innerHTML = `<span>阶段:${{fo.stage}} | 干预:${{fo.intervention}}</span><span>净空:${{fo.h_clear}}m | 自间距:${{fo.s_clear}}m</span>`;
}}
syncRl(); drawRl();

// Table 2: Collab
let t2 = '<tr><th>协作场景 / Seed</th><th>耗时</th><th>机器人完成</th><th>人工拿走完成</th><th>提议/接受/取消</th><th>最小人机净空</th><th>最小自间距</th><th>安全门禁</th></tr>';
R.collab_episodes.forEach(c => {{
  t2 += `<tr><td><b>${{c.scenario}}</b> (${{c.seed}})</td><td>${{c.duration_s}}s</td><td class="good">${{c.counts.robot_completed}}</td><td class="good">${{c.counts.human_completed}}</td><td>${{c.counts.delegations_proposed}} / ${{c.counts.delegations_accepted}} / ${{c.counts.delegations_cancelled}}</td><td>${{c.min_human_clearance_m}} m</td><td>${{c.min_self_clearance_m}} m</td><td class="good">${{c.passed_gates?'PASS':'FAIL'}}</td></tr>`;
}});
document.getElementById('colTable').innerHTML = t2;

let cIdx = 0, cF = 0, cPlay = true;
const colTabs = document.getElementById('colTabs');
R.collab_episodes.forEach((c, i) => {{
  const btn = document.createElement('button');
  btn.className = 'tab' + (i===0?' active':'');
  btn.textContent = `${{c.scenario}} (机:${{c.counts.robot_completed}} 人:${{c.counts.human_completed}})`;
  btn.onclick = () => {{ cIdx=i; cF=0; colTabs.querySelectorAll('.tab').forEach((x,j)=>x.classList.toggle('active',j===i)); syncCol(); drawCol(); }};
  colTabs.appendChild(btn);
}});
const slCol = document.getElementById('slCol');
slCol.oninput = () => {{ cF = +slCol.value; drawCol(); }};
document.getElementById('playCol').onclick = () => {{ cPlay = !cPlay; }};
function syncCol() {{
  const c = R.collab_episodes[cIdx];
  slCol.max = Math.max(0, c.frames.length - 1);
  document.getElementById('evCol').innerHTML = '<b>真实 Isaac 3D 任务账本事件流：</b><br>' + (c.events.length ? c.events.map(e => `[t=${{e.time_s.toFixed(2)}}s] <b>${{e.kind}}</b> (${{e.target_id}}) ${{e.reason||''}}`).join('<br>') : '无委派/取消事件');
}}
function drawCol() {{
  const c = R.collab_episodes[cIdx];
  const f = c.frames[Math.min(cF, c.frames.length-1)];
  slCol.value = cF;
  document.getElementById('tCol').textContent = `t=${{f.t.toFixed(2)}}s`;
  document.getElementById('imgCol').src = IMG_PREFIX + f.img;
  document.getElementById('metaCol').innerHTML = `<span>阶段:${{f.stage}} | 目标:${{f.active_target||'-'}} | 授权:${{f.auth_action}}</span><span>净空:${{f.h_clear}}m | 自间距:${{f.s_clear}}m | 安全:${{f.safety}}</span>`;
}}
syncCol(); drawCol();

document.getElementById('prevRl').onclick = () => {{ rlPlay = false; rlF = Math.max(0, rlF - 1); drawRl(); }};
document.getElementById('nextRl').onclick = () => {{ rlPlay = false; rlF = Math.min(+slRl.max, rlF + 1); drawRl(); }};
document.getElementById('prevCol').onclick = () => {{ cPlay = false; cF = Math.max(0, cF - 1); drawCol(); }};
document.getElementById('nextCol').onclick = () => {{ cPlay = false; cF = Math.min(+slCol.max, cF + 1); drawCol(); }};
let rlTimer = null, colTimer = null;
function startRlTimer() {{ clearInterval(rlTimer); rlTimer = setInterval(() => {{ if (rlPlay) {{ rlF = (rlF + 1) % (+slRl.max + 1); drawRl(); }} }}, +document.getElementById('spdRl').value); }}
function startColTimer() {{ clearInterval(colTimer); colTimer = setInterval(() => {{ if (cPlay) {{ cF = (cF + 1) % (+slCol.max + 1); drawCol(); }} }}, +document.getElementById('spdCol').value); }}
document.getElementById('spdRl').onchange = startRlTimer;
document.getElementById('spdCol').onchange = startColTimer;
startRlTimer(); startColTimer();
</script>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def write_gui_launcher() -> None:
    bat = ROOT / "viewer" / "启动真实IsaacGUI实时3D演示.cmd"
    bat.write_text(
        "@echo off\r\n"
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
        "echo [INFO] Launching REAL Isaac Sim 3D GUI with Residual PPO v2 + TargetLedger + Safety Shield...\r\n"
        "call \"D:\\isaacsim\\python.bat\" -u \"D:\\jaka_vla_paper\\scripts\\02b_real_isaac_closed_loop.py\" --mode gui\r\n"
        "pause\r\n",
        encoding="utf-8",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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

    log_path = OUT_DIR / "isaac_verify.log"
    print("[LAUNCHER] Launching real Isaac Sim headless verification...", flush=True)
    with log_path.open("wb") as log:
        res = subprocess.run(
            [os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"), "/d", "/c", r"D:\isaacsim\python.bat", "-u", str(ROOT / "scripts" / "02b_real_isaac_closed_loop.py"), "--mode", "verify"],
            cwd=str(ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=900,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    print(f"[LAUNCHER] Isaac exit code: {res.returncode}", flush=True)
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    # Print key lines
    for line in txt.splitlines():
        if any(tag in line for tag in ["[ISAAC-", "  base:", "  ours:", "  human_", "  hesitate_", "Traceback", "Error", "Exception"]):
            print(line, flush=True)
    if res.returncode != 0:
        print("--- LOG TAIL ---")
        print(txt[-2500:])
        raise SystemExit(res.returncode)

    report_path = OUT_DIR / "real_isaac_report.json"
    html_path = ROOT / "viewer" / "phase2_5_real_isaac_3d.html"
    build_real_3d_viewer(report_path, html_path)
    (ROOT / "viewer" / "打开阶段2.5真实Isaac3D闭环效果.cmd").write_text(
        '@echo off\r\nstart "" "%~dp0phase2_5_real_isaac_3d.html"\r\n', encoding="utf-8"
    )
    write_gui_launcher()
    print(f"[LAUNCHER] Built 3D HTML viewer: {html_path}", flush=True)


if __name__ == "__main__":
    main()
