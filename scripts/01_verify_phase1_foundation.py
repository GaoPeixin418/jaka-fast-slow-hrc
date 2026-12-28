"""Phase 1 Verification Suite:
1. Direct Before/After Self-Collision Stress Test on exact r2 worst-case targets (x=0.05..0.15 descend).
2. Full 7-Scenario Closed-Loop Collaborative HRC Verification (TargetLedger + BoundedSemanticGate + DelegationWaitState + Safety-v3.2-r2).
3. Generates interactive local HTML viewer at D:\\jaka_vla_paper\\viewer\\phase1_verification.html + .cmd launcher.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.closed_loop_env import CollaborativeHRCClosedLoopEnv, SCENARIO_FAMILIES
from paper_hrc.collaboration_ledger import DelegationWaitState
from paper_hrc.kinematics import JakaURDFKinematics


def run_self_collision_before_after(cfg_path: Path) -> dict:
    """Reproduce the r2 descend (2,6) collapse with legacy IK params vs our self-collision-aware IK."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rcfg = cfg["robot"]
    scfg = rcfg["self_collision"]
    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"],
        rcfg["joint_names"],
        rcfg["ee_link_name"],
        base_position=rcfg["base_position"],
        base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"],
        self_link_radius=float(scfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    # Exact left-edge conveyor descend points where r2 episode_910100 collapsed to 0.000036 m
    test_targets = [
        np.array([0.05, -1.02, 0.24]),
        np.array([0.08, -1.00, 0.24]),
        np.array([0.12, -1.03, 0.24]),
        np.array([0.18, -1.01, 0.24]),
        np.array([0.32, -1.02, 0.24]),
    ]

    def _run(mode: str) -> dict:
        min_pt = float("inf")
        min_cap = float("inf")
        worst_pair = None
        final_errs = []
        for tgt in test_targets:
            q = home_q.copy()
            # Move from pre_grasp -> descend -> place -> reset
            waypoints = [tgt + np.array([0, 0, 0.16]), tgt, np.array([0.10, -0.82, 0.45]), np.array([0.20, -0.86, 0.56])]
            for wi, wp in enumerate(waypoints):
                for _ in range(90):
                    if mode == "legacy_no_self_guard":
                        q, _, _ = ik.step_ik(
                            q, wp,
                            damping=0.04, gain=0.85, max_joint_delta=0.025,
                            posture_center=home_q, posture_gain=0.20, wrist_reg_weight=0.0,
                            target_tool_axis_world=np.array([0, 0, -1.0]),
                            tool_axis_local=np.array([0, 0, 1.0]),
                            orientation_weight=0.01,
                            self_soft_margin=-1.0, self_hard_margin=-1.0, self_repulsive_gain=0.0,
                        )
                    else:
                        q, _, _ = ik.step_ik(
                            q, wp,
                            damping=float(rcfg["ik_damping"]),
                            gain=float(rcfg["ik_gain"]),
                            max_joint_delta=float(rcfg["max_joint_delta_rad"]),
                            posture_center=home_q,
                            posture_gain=float(rcfg["ik_posture_gain"]) * (1.2 if wi <= 1 else 2.0),
                            wrist_reg_weight=float(scfg["wrist_reg_weight"]),
                            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                            orientation_weight=float(rcfg["ik_orientation_weight"]),
                            self_soft_margin=float(scfg["soft_margin_m"]),
                            self_hard_margin=float(scfg["hard_margin_m"]),
                            self_repulsive_gain=float(scfg["repulsive_gain"]),
                        )
                    rep = ik.self_clearance_report(q)
                    if rep.min_point_clearance_m < min_pt:
                        min_pt = rep.min_point_clearance_m
                        worst_pair = rep.worst_point_pair
                    min_cap = min(min_cap, rep.min_capsule_clearance_m)
                if wi == 1:  # descend accuracy
                    final_errs.append(float(np.linalg.norm(ik.fk(q) - wp)))
        return {
            "min_point_clearance_m": round(min_pt, 5),
            "worst_point_pair": list(worst_pair) if worst_pair else None,
            "min_capsule_clearance_m": round(min_cap, 5),
            "mean_descend_error_m": round(float(np.mean(final_errs)), 5),
            "max_descend_error_m": round(float(np.max(final_errs)), 5),
            "passed_0_035m_gate": bool(min_pt >= 0.035 and min_cap >= 0.035),
        }

    return {
        "legacy_ik_without_self_guard": _run("legacy_no_self_guard"),
        "fixed_self_collision_aware_ik": _run("fixed"),
    }


def run_wait_pose_unit_check() -> dict:
    ctrl = DelegationWaitState(np.array([0.20, -0.86, 0.56]), wait_pose_tolerance_m=0.035, stationary_joint_speed_rad_s=0.05)
    s1 = ctrl.post_delegation_stage(np.array([0.205, -0.862, 0.558]), np.zeros(6), has_alternate_robot_target=False)
    s2 = ctrl.post_delegation_stage(np.array([0.35, -1.00, 0.30]), np.zeros(6), has_alternate_robot_target=False)
    s3 = ctrl.post_delegation_stage(np.array([0.205, -0.862, 0.558]), np.zeros(6), has_alternate_robot_target=True)
    return {
        "at_wait_pose_no_alt": s1,
        "mid_reach_no_alt": s2,
        "has_alt_target": s3,
        "redundant_resets_avoided": ctrl.redundant_resets_avoided,
        "passed": (s1 == "waiting_after_delegation" and s2 == "reset" and s3 == "pre_grasp"),
    }


def build_html_viewer(report: dict, out_html: Path) -> None:
    payload = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>阶段1验证：自碰撞修复 + 人工拿走账本 + 闭环安全验证</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ background: #1e293b; padding: 14px 20px; border-bottom: 1px solid #334155; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }}
  h1 {{ margin: 0; font-size: 18px; color: #f8fafc; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .ok {{ background: #065f46; color: #a7f3d0; }}
  .bad {{ background: #7f1d1d; color: #fecaca; }}
  .grid {{ display: grid; grid-template-columns: 360px 1fr; gap: 14px; padding: 14px; max-width: 1440px; margin: 0 auto; }}
  @media (max-width: 960px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .card h2 {{ margin: 0 0 10px; font-size: 15px; color: #93c5fd; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 6px 5px; text-align: left; }}
  th {{ color: #94a3b8; }}
  .scen-btn {{ display: block; width: 100%; text-align: left; margin-bottom: 6px; padding: 8px 10px; background: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; cursor: pointer; font-size: 13px; }}
  .scen-btn.active {{ border-color: #38bdf8; background: #0c4a6e; }}
  .canvases {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  canvas {{ width: 100%; height: 320px; background: #020617; border: 1px solid #334155; border-radius: 8px; }}
  .controls {{ display: flex; align-items: center; gap: 10px; margin: 10px 0; flex-wrap: wrap; }}
  button.ctrl {{ background: #2563eb; color: #fff; border: none; padding: 6px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  input[type=range] {{ flex: 1; min-width: 180px; }}
  .telemetry {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-top: 8px; }}
  .kpi {{ background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 8px; }}
  .kpi .lbl {{ font-size: 11px; color: #94a3b8; }}
  .kpi .val {{ font-size: 14px; font-weight: 700; margin-top: 2px; }}
  .events {{ max-height: 150px; overflow-y: auto; font-size: 12px; background: #0f172a; padding: 8px; border-radius: 6px; border: 1px solid #334155; margin-top: 10px; }}
</style>
</head>
<body>
<header>
  <h1>阶段 1 底座验证：自碰撞修复 + 人工拿走账本 + 有界语义门控</h1>
  <span id="overallBadge" class="badge ok">加载中...</span>
</header>
<div class="grid">
  <div>
    <div class="card" style="margin-bottom:14px;">
      <h2>1. 自碰撞修复前后对照（左端 Descend 极值测试）</h2>
      <table id="scTable"></table>
    </div>
    <div class="card">
      <h2>2. 7 类协作闭环场景切换</h2>
      <div id="scenList"></div>
    </div>
  </div>
  <div class="card">
    <h2 id="scenTitle">场景回放</h2>
    <div class="canvases">
      <canvas id="topCanvas" width="480" height="320"></canvas>
      <canvas id="sideCanvas" width="480" height="320"></canvas>
    </div>
    <div class="controls">
      <button class="ctrl" id="playBtn">播放 / 暂停</button>
      <input type="range" id="slider" min="0" max="1" value="0"/>
      <span id="timeLbl" style="font-size:13px;min-width:95px;">t = 0.00 s</span>
    </div>
    <div class="telemetry" id="kpis"></div>
    <div class="events" id="eventLog"></div>
  </div>
</div>
<script>
const DATA = {payload};
const overallOk = DATA.all_gates_passed;
const badge = document.getElementById('overallBadge');
badge.textContent = overallOk ? '全部安全与账本门禁通过' : '存在未通过项';
badge.className = 'badge ' + (overallOk ? 'ok' : 'bad');

const sc = DATA.self_collision_benchmark;
document.getElementById('scTable').innerHTML = `
  <tr><th>指标</th><th>修复前(无自碰撞护栏)</th><th>修复后(全阶段自碰撞IK)</th></tr>
  <tr><td>最低点对自间距(含2-6)</td><td style="color:#fca5a5">${{sc.legacy_ik_without_self_guard.min_point_clearance_m}} m</td><td style="color:#86efac">${{sc.fixed_self_collision_aware_ik.min_point_clearance_m}} m</td></tr>
  <tr><td>最低连杆胶囊自间距</td><td style="color:#fca5a5">${{sc.legacy_ik_without_self_guard.min_capsule_clearance_m}} m</td><td style="color:#86efac">${{sc.fixed_self_collision_aware_ik.min_capsule_clearance_m}} m</td></tr>
  <tr><td>平均抓取末端误差</td><td>${{sc.legacy_ik_without_self_guard.mean_descend_error_m}} m</td><td>${{sc.fixed_self_collision_aware_ik.mean_descend_error_m}} m</td></tr>
  <tr><td>≥0.035m 门禁</td><td>${{sc.legacy_ik_without_self_guard.passed_0_035m_gate ? '通过' : '失败'}}</td><td style="color:#86efac">${{sc.fixed_self_collision_aware_ik.passed_0_035m_gate ? '通过' : '失败'}}</td></tr>
`;

let curIdx = 0, frameIdx = 0, playing = true, timer = null;
const scenList = document.getElementById('scenList');
DATA.episodes.forEach((ep, idx) => {{
  const btn = document.createElement('button');
  btn.className = 'scen-btn' + (idx === 0 ? ' active' : '');
  const ok = ep.passed_human_clearance_gate && ep.passed_self_clearance_gate;
  btn.innerHTML = `<b>${{ep.scenario}}</b> <span style="float:right;color:${{ok?'#86efac':'#fca5a5'}}">${{ok?'PASS':'FAIL'}}</span><br><small style="color:#94a3b8">机完成:${{ep.counts.robot_completed}} | 人拿走完成:${{ep.counts.human_completed}} | 净空:${{ep.min_human_clearance_m.toFixed(3)}}m | 自间距:${{ep.min_self_point_clearance_m.toFixed(3)}}m</small>`;
  btn.onclick = () => {{ curIdx = idx; frameIdx = 0; document.querySelectorAll('.scen-btn').forEach((b,i)=>b.classList.toggle('active', i===idx)); loadScenario(); }};
  scenList.appendChild(btn);
}});

const slider = document.getElementById('slider');
slider.oninput = () => {{ frameIdx = +slider.value; renderFrame(); }};
document.getElementById('playBtn').onclick = () => {{ playing = !playing; }};

function loadScenario() {{
  const ep = DATA.episodes[curIdx];
  document.getElementById('scenTitle').textContent = `场景回放：${{ep.scenario}} (seed=${{ep.seed}}, 人可接手=${{ep.human_available}})`;
  slider.max = Math.max(0, ep.frames.length - 1);
  slider.value = frameIdx;
  const evHtml = ep.events.length
    ? ep.events.map(e => `[t=${{e.time_s.toFixed(2)}}s] <b>${{e.kind}}</b> (${{e.target_id}}) ${{e.reason||''}}`).join('<br>')
    : '无特殊委派/取消事件';
  document.getElementById('eventLog').innerHTML = '<b>任务账本事件时间轴：</b><br>' + evHtml;
  renderFrame();
}}

function drawProjection(canvas, fr, mode) {{
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  // Coordinate transform
  const mapPt = (p) => mode === 'top'
    ? [(p[0] + 0.15) / 1.05 * W, (1.0 - (p[1] + 1.65) / 1.20) * H]
    : [(p[1] + 1.65) / 1.20 * W, (1.0 - (p[2] - 0.05) / 0.85) * H];

  // Grid & label
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {{
    ctx.beginPath(); ctx.moveTo(0, H*i/5); ctx.lineTo(W, H*i/5); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(W*i/5, 0); ctx.lineTo(W*i/5, H); ctx.stroke();
  }}
  ctx.fillStyle = '#94a3b8'; ctx.font = '12px sans-serif';
  ctx.fillText(mode === 'top' ? '俯视图 (X-Y 平面)' : '侧视图 (Y-Z 平面)', 10, 18);

  // Conveyor band
  if (mode === 'top') {{
    const [x1, y1] = mapPt([-0.15, -0.95, 0.15]);
    const [x2, y2] = mapPt([0.85, -1.09, 0.15]);
    ctx.fillStyle = 'rgba(148,163,184,0.14)';
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    const [bx, by] = mapPt([0.10, -0.82, 0.17]);
    ctx.strokeStyle = '#f472b6'; ctx.strokeRect(bx-14, by-14, 28, 28);
    ctx.fillStyle = '#f472b6'; ctx.fillText('放置框', bx-16, by-18);
  }}

  // Human capsule
  const hc = fr.human_center, ax = fr.human_axis;
  const pA = [hc[0]-0.17*ax[0], hc[1]-0.17*ax[1], hc[2]-0.17*ax[2]];
  const pB = [hc[0]+0.17*ax[0], hc[1]+0.17*ax[1], hc[2]+0.17*ax[2]];
  const [hx1, hy1] = mapPt(pA), [hx2, hy2] = mapPt(pB);
  ctx.strokeStyle = '#facc15'; ctx.lineWidth = 14; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(hx1, hy1); ctx.lineTo(hx2, hy2); ctx.stroke();
  const [wx, wy] = mapPt(fr.human_wp);
  ctx.fillStyle = '#fef08a'; ctx.beginPath(); ctx.arc(wx, wy, 5, 0, 6.28); ctx.fill();

  // Targets
  Object.entries(fr.targets).forEach(([tid, rec]) => {{
    if (!rec.visible) return;
    const [tx, ty] = mapPt(rec.position);
    ctx.fillStyle = tid === 'red' ? '#ef4444' : '#3b82f6';
    ctx.beginPath(); ctx.arc(tx, ty, 8, 0, 6.28); ctx.fill();
    ctx.strokeStyle = rec.owner === 'human' ? '#facc15' : '#fff';
    ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = '#e2e8f0'; ctx.font = '11px sans-serif';
    ctx.fillText(`${{tid}}(${{rec.owner[0]}})`, tx+10, ty+4);
  }});

  // JAKA robot links
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 5; ctx.lineCap = 'round';
  ctx.beginPath();
  fr.links.forEach((pt, idx) => {{
    const [rx, ry] = mapPt(pt);
    if (idx === 0) ctx.moveTo(rx, ry); else ctx.lineTo(rx, ry);
  }});
  ctx.stroke();
  fr.links.forEach((pt, idx) => {{
    const [rx, ry] = mapPt(pt);
    ctx.fillStyle = idx === fr.links.length - 1 ? '#22c55e' : '#e0f2fe';
    ctx.beginPath(); ctx.arc(rx, ry, idx === fr.links.length - 1 ? 6 : 4, 0, 6.28); ctx.fill();
  }});
}}

function renderFrame() {{
  const ep = DATA.episodes[curIdx];
  const fr = ep.frames[frameIdx] || ep.frames[0];
  slider.value = frameIdx;
  document.getElementById('timeLbl').textContent = `t = ${{fr.t.toFixed(2)}} s`;
  drawProjection(document.getElementById('topCanvas'), fr, 'top');
  drawProjection(document.getElementById('sideCanvas'), fr, 'side');
  document.getElementById('kpis').innerHTML = `
    <div class="kpi"><div class="lbl">执行阶段 / 目标</div><div class="val">${{fr.stage}} / ${{fr.active_target||'-'}}</div></div>
    <div class="kpi"><div class="lbl">慢系统原始 → 授权</div><div class="val">${{fr.raw_action}} → ${{fr.auth_action}}</div></div>
    <div class="kpi"><div class="lbl">人机净空 / 安全层</div><div class="val" style="color:${{fr.h_clear>=0.08?'#86efac':'#fca5a5'}}">${{fr.h_clear.toFixed(3)}} m (${{fr.safety}})</div></div>
    <div class="kpi"><div class="lbl">自间距(点对 / 胶囊)</div><div class="val" style="color:${{fr.self_pt_clear>=0.035?'#86efac':'#fca5a5'}}">${{fr.self_pt_clear.toFixed(3)}} / ${{fr.self_cap_clear.toFixed(3)}} m</div></div>
    <div class="kpi"><div class="lbl">机器人完成 / 人工拿走</div><div class="val">${{ep.counts.robot_completed}} / ${{ep.counts.human_completed}}</div></div>
    <div class="kpi"><div class="lbl">提议/接受/取消</div><div class="val">${{ep.counts.delegations_proposed}} / ${{ep.counts.delegations_accepted}} / ${{ep.counts.delegations_cancelled}}</div></div>
  `;
}}

loadScenario();
setInterval(() => {{
  if (!playing) return;
  const ep = DATA.episodes[curIdx];
  frameIdx = (frameIdx + 1) % ep.frames.length;
  renderFrame();
}}, 80);
</script>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    cfg_path = ROOT / "configs" / "paper_base.yaml"
    sc_bench = run_self_collision_before_after(cfg_path)
    wait_check = run_wait_pose_unit_check()
    env = CollaborativeHRCClosedLoopEnv(cfg_path)

    episodes = []
    for idx, scen in enumerate(SCENARIO_FAMILIES):
        res = env.run_episode(scen, seed=10100 + idx, record_frames=True)
        episodes.append(res)

    all_passed = (
        sc_bench["fixed_self_collision_aware_ik"]["passed_0_035m_gate"]
        and wait_check["passed"]
        and all(ep["passed_human_clearance_gate"] and ep["passed_self_clearance_gate"] for ep in episodes)
    )

    out_dir = ROOT / "experiments" / "phase1_foundation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Summary without heavy frame arrays
    summary = {
        "all_gates_passed": all_passed,
        "self_collision_benchmark": sc_bench,
        "wait_pose_unit_check": wait_check,
        "episodes": [{k: v for k, v in ep.items() if k != "frames"} for ep in episodes],
    }
    (out_dir / "phase1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Full payload for HTML viewer
    viewer_data = {
        "all_gates_passed": all_passed,
        "self_collision_benchmark": sc_bench,
        "wait_pose_unit_check": wait_check,
        "episodes": episodes,
    }
    html_path = ROOT / "viewer" / "phase1_verification.html"
    build_html_viewer(viewer_data, html_path)
    (ROOT / "viewer" / "打开阶段1验证结果.cmd").write_text(
        '@echo off\r\nstart "" "%~dp0phase1_verification.html"\r\n', encoding="utf-8"
    )

    print("=== SELF-COLLISION BENCHMARK ===")
    print(json.dumps(sc_bench, ensure_ascii=False, indent=2))
    print("=== WAIT POSE CHECK ===")
    print(json.dumps(wait_check, ensure_ascii=False, indent=2))
    print("=== 7-SCENARIO CLOSED-LOOP SUMMARY ===")
    for ep in episodes:
        c = ep["counts"]
        print(
            f"{ep['scenario']:26s} | dur={ep['duration_s']:5.2f}s | rob={c['robot_completed']} hum={c['human_completed']} "
            f"prop={c['delegations_proposed']} acc={c['delegations_accepted']} can={c['delegations_cancelled']} | "
            f"h_clr={ep['min_human_clearance_m']:.4f}m | s_pt={ep['min_self_point_clearance_m']:.4f}m | "
            f"s_cap={ep['min_self_capsule_clearance_m']:.4f}m | PASS={ep['passed_human_clearance_gate'] and ep['passed_self_clearance_gate']}"
        )
    print(f"ALL GATES PASSED: {all_passed}")


if __name__ == "__main__":
    main()
