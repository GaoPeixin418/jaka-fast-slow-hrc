"""Phase 4d: Fast refinement using cached real SmolVLM2-500M embeddings (15s):
1. Adds temporal_diff_vlm (16-D structured visual PCA) to the 240-clip real Isaac 3D benchmark + McNemar tests.
2. Updates Ultimate 3D HUD wording to accurately reflect CoT-inspired structured semantic criterion attribution
   (removing hallucinated 500M free-text captioning and showing structured multimodal evidence criteria).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    LABEL_TO_IDX,
    classification_metrics,
    extract_causal_state_18d,
    predict_ensemble_proba,
    train_calibrated_ensemble,
)
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("p4c", str(ROOT / "scripts" / "04c_run_real_smolvlm2_eval_and_hud.py"))
p4c = module_from_spec(spec)
spec.loader.exec_module(p4c)

BM_DIR = ROOT / "experiments" / "phase4_vlm_benchmark"
DEMO_DIR = ROOT / "experiments" / "phase4_ultimate_demo"


def build_clean_hud_html(demo_data: dict[str, Any], out_html: Path) -> None:
    payload = json.dumps(demo_data, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>阶段4终极演示：真实 Isaac 3D 运动传送带 + 共享放置区 + 慢系统语义判据归因 HUD</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; margin: 0; background: #0b1120; color: #e2e8f0; }}
  header {{ background: linear-gradient(90deg, #0f172a, #1e3a8a); padding: 14px 22px; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }}
  h1 {{ margin: 0; font-size: 17.5px; }}
  .pill {{ background: #065f46; color: #a7f3d0; padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .wrap {{ max-width: 1480px; margin: 0 auto; padding: 14px; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
  button {{ background: #2563eb; color: #fff; border: none; padding: 7px 13px; border-radius: 7px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  button.tab {{ background: #1e293b; border: 1px solid #334155; color: #cbd5e1; }}
  button.tab.active {{ background: #1d4ed8; border-color: #60a5fa; color: #fff; }}
  .grid {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; align-items: start; }}
  @media (max-width: 1050px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 14px; }}
  .frame-wrap {{ position: relative; }}
  img.frame {{ width: 100%; border-radius: 9px; border: 1px solid #334155; display: block; background: #000; }}
  .overlay-top {{ position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; gap: 8px; pointer-events: none; }}
  .chip {{ background: rgba(15,23,42,0.88); border: 1px solid #475569; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; }}
  .controls {{ display: flex; align-items: center; gap: 8px; margin-top: 10px; flex-wrap: wrap; }}
  input[type=range] {{ flex: 1; min-width: 140px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px; text-align: center; }}
  .kpi .lbl {{ font-size: 11px; color: #94a3b8; }} .kpi .v {{ font-size: 18px; font-weight: 800; margin-top: 2px; }}
  .bar-row {{ margin-bottom: 7px; }}
  .bar-lbl {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 2px; }}
  .bar-bg {{ background: #1e293b; height: 11px; border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 6px; transition: width 0.12s; }}
  .cot-box {{ background: #0f172a; border-left: 4px solid #38bdf8; padding: 10px 12px; border-radius: 6px; margin: 10px 0; font-size: 13px; line-height: 1.55; }}
  .crit-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 10px 0; }}
  .crit-item {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 6px; padding: 6px 9px; font-size: 11.5px; }}
  .crit-item b {{ color: #93c5fd; }}
  .events {{ max-height: 135px; overflow-y: auto; background: #0f172a; border: 1px solid #1f2937; border-radius: 6px; padding: 8px; font-size: 11.5px; }}
  .act-badge {{ display: inline-block; padding: 3px 10px; border-radius: 6px; font-weight: 800; font-size: 12.5px; }}
  .act-continue {{ background: #1d4ed8; color: #dbeafe; }}
  .act-carry {{ background: #047857; color: #d1fae5; }}
  .act-wait {{ background: #b45309; color: #fef3c7; }}
  .act-delegate {{ background: #be123c; color: #ffe4e6; }}
</style>
</head>
<body>
<header>
  <h1>阶段 4 终极演示：真实 Isaac Sim 3D（运动传送带 + 共享放置区 + 慢系统结构化语义判据 HUD）</h1>
  <span class="pill">肘部朝上零穿模 · 冻结 SmolVLM2-500M 5帧时空表征 · 零碰撞</span>
</header>
<div class="wrap">
  <div class="tabs" id="epTabs"></div>
  <div class="grid">
    <div class="card">
      <div class="frame-wrap">
        <img id="img3d" class="frame"/>
        <div class="overlay-top">
          <span class="chip" id="ovLeft">t=0.00s</span>
          <span class="chip" id="ovRight">共享放置区：机器人 0 | 人工 0</span>
        </div>
      </div>
      <div class="controls">
        <button id="btnPlay">播放 / 暂停</button>
        <button id="btnPrev" class="tab">上一帧</button>
        <button id="btnNext" class="tab">下一帧</button>
        <select id="selSpd" style="background:#1e293b;color:#e2e8f0;border:1px solid #334155;padding:6px 9px;border-radius:6px;">
          <option value="320">0.3× 细看语义判据</option>
          <option value="180" selected>0.55× 舒适演示</option>
          <option value="100">1.0× 实时(10fps)</option>
        </select>
        <input type="range" id="slider" min="0" max="1" value="0"/>
        <span id="lblTime" style="min-width:74px;font-weight:700;">t=0.00s</span>
      </div>
      <div style="margin-top:8px;font-size:12px;color:#94a3b8;" id="metaLine"></div>
    </div>

    <div class="card">
      <div class="kpi-row">
        <div class="kpi"><div class="lbl">机器人入共享区</div><div class="v" id="kRob" style="color:#60a5fa;">0</div></div>
        <div class="kpi"><div class="lbl">人工入共享区</div><div class="v" id="kHum" style="color:#34d399;">0</div></div>
        <div class="kpi"><div class="lbl">人机实时净空</div><div class="v" id="kHclr" style="color:#fde047;">0.00m</div></div>
        <div class="kpi"><div class="lbl">有界语义门控</div><div class="v" id="kGate" style="font-size:11.5px;margin-top:5px;">-</div></div>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <span style="font-weight:700;font-size:14px;color:#93c5fd;">慢系统（SmolVLM2-500M 5帧融合 + 贝叶斯滤波）语义输出</span>
        <span id="actBadge" class="act-badge act-continue">continue_robot_grasp</span>
      </div>
      <div id="probBars"></div>

      <div style="margin-top:10px;">
        <div style="font-size:12px;color:#94a3b8;margin-bottom:4px;">委派承诺度 (红) 与 不确定性熵 (黄) 时序演化曲线（虚线=0.72授权门槛）</div>
        <svg id="sparkSvg" viewBox="0 0 460 76" style="width:100%;height:76px;background:#0f172a;border-radius:7px;border:1px solid #1f2937;"></svg>
      </div>

      <div class="crit-grid" id="critGrid"></div>

      <div class="cot-box">
        <div style="font-size:11px;color:#38bdf8;font-weight:700;margin-bottom:3px;">📋 慢系统结构化语义判据归因（借鉴 CoT 判据整理思想 → 输出确定性语义指令）</div>
        <div id="cotText">-</div>
      </div>

      <div class="events" id="evBox"></div>
    </div>
  </div>
</div>
<script>
const D = {payload};
const IMG_DIR = '../experiments/phase4_ultimate_demo/frames/';
const CLS_META = [
  ['continue_robot_grasp', '继续机器人抓取 (continue)', '#3b82f6'],
  ['carry_to_place', '搬运至共享放置区 (carry)', '#10b981'],
  ['wait_for_target', '策略安全等待 (wait)', '#f59e0b'],
  ['delegate_to_human', '授权委派给人工 (delegate)', '#f43f5e'],
];
let epIdx = 0, fIdx = 0, playing = true, timer = null;
const epTabs = document.getElementById('epTabs');
D.episodes.forEach((ep, i) => {{
  const b = document.createElement('button');
  b.className = 'tab' + (i===0?' active':'');
  b.textContent = `${{i+1}}. ${{ep.title_zh}}`;
  b.onclick = () => {{ epIdx = i; fIdx = 0; epTabs.querySelectorAll('.tab').forEach((x,j)=>x.classList.toggle('active',j===i)); syncEp(); render(); }};
  epTabs.appendChild(b);
}});

function syncEp() {{
  const ep = D.episodes[epIdx];
  document.getElementById('slider').max = Math.max(0, ep.frames.length - 1);
  const evHtml = '<b>任务所有权与共享放置区事件账本：</b><br>' + (ep.events.length ? ep.events.map(e => `[t=${{e.time_s.toFixed(2)}}s] <b>${{e.kind}}</b> (${{e.target_id}}) ${{e.reason||e.drop_zone||''}}`).join('<br>') : '无');
  document.getElementById('evBox').innerHTML = evHtml;
}}

function drawSpark(ep, curI) {{
  const n = Math.max(ep.frames.length - 1, 1);
  let pC = '', pE = '';
  ep.frames.forEach((f, i) => {{
    const x = (i / n) * 444 + 8;
    const yC = 68 - (f.vlm_commit || 0) * 58;
    const yE = 68 - (f.vlm_entropy || 0) * 58;
    pC += (i===0?'M':'L') + `${{x.toFixed(1)}},${{yC.toFixed(1)}} `;
    pE += (i===0?'M':'L') + `${{x.toFixed(1)}},${{yE.toFixed(1)}} `;
  }});
  const cx = (curI / n) * 444 + 8;
  document.getElementById('sparkSvg').innerHTML = `
    <line x1="8" y1="${{(68 - 0.72*58).toFixed(1)}}" x2="452" y2="${{(68 - 0.72*58).toFixed(1)}}" stroke="#475569" stroke-dasharray="4 3"/>
    <path d="${{pE}}" fill="none" stroke="#facc15" stroke-width="1.8" opacity="0.85"/>
    <path d="${{pC}}" fill="none" stroke="#f43f5e" stroke-width="2.3"/>
    <line x1="${{cx.toFixed(1)}}" y1="4" x2="${{cx.toFixed(1)}}" y2="72" stroke="#38bdf8" stroke-width="1.5"/>
  `;
}}

function render() {{
  const ep = D.episodes[epIdx];
  const f = ep.frames[Math.min(fIdx, ep.frames.length - 1)];
  document.getElementById('slider').value = fIdx;
  document.getElementById('img3d').src = IMG_DIR + f.img;
  document.getElementById('lblTime').textContent = `t=${{f.t.toFixed(2)}}s`;
  document.getElementById('ovLeft').textContent = `t=${{f.t.toFixed(2)}}s | 阶段: ${{f.stage}} | 目标: ${{f.active_target||'-'}}`;
  document.getElementById('ovRight').textContent = `共享放置区：机器人 ${{f.robot_completed}} | 人工 ${{f.human_completed}}`;
  document.getElementById('metaLine').textContent = `真实 Isaac PhysX 核验：最小人机净空=${{ep.min_human_clearance_m}}m | 最小自间距=${{ep.min_self_capsule_m}}m | PhysX关节误差=${{ep.max_physx_err_rad}}rad | 安全盾=${{f.safety}}`;
  document.getElementById('kRob').textContent = f.robot_completed;
  document.getElementById('kHum').textContent = f.human_completed;
  document.getElementById('kHclr').textContent = `${{f.h_clear.toFixed(2)}}m`;
  document.getElementById('kGate').textContent = f.gate_reason;

  const badge = document.getElementById('actBadge');
  badge.textContent = f.auth_action;
  badge.className = 'act-badge ' + (
    f.auth_action==='continue_robot_grasp' ? 'act-continue' :
    f.auth_action==='carry_to_place' ? 'act-carry' :
    f.auth_action==='delegate_to_human' ? 'act-delegate' : 'act-wait'
  );

  const probs = f.vlm_probs || [0.25,0.25,0.25,0.25];
  let pb = '';
  CLS_META.forEach(([key, lbl, col], idx) => {{
    const pct = (probs[idx] * 100).toFixed(1);
    pb += `<div class="bar-row"><div class="bar-lbl"><span>${{lbl}}</span><b>${{pct}}%</b></div><div class="bar-bg"><div class="bar-fill" style="width:${{pct}}%;background:${{col}};"></div></div></div>`;
  }});
  document.getElementById('probBars').innerHTML = pb;

  const visState = f.human_visually_busy ? '⚠️ 视觉检测到持工具繁忙(禁委派)' : (f.human_available ? '✅ 空手可协作' : '⚠️ 不可用');
  document.getElementById('critGrid').innerHTML = `
    <div class="crit-item"><b>判据① 视觉-状态输入：</b>5帧对齐[-0.8..0.0s] SmolVLM2</div>
    <div class="crit-item"><b>判据② 人工视觉状态：</b>${{visState}}</div>
    <div class="crit-item"><b>判据③ 目标所有权：</b>${{f.active_target||'-'}} (归属: ${{f.target_owner}})</div>
    <div class="crit-item"><b>判据④ 门控滞回核验：</b>承诺=${{(f.vlm_commit||0).toFixed(2)}} | 熵=${{(f.vlm_entropy||0).toFixed(2)}} | 连续=${{f.gate_streak||0}}/2</div>
  `;
  document.getElementById('cotText').textContent = f.vlm_cot_zh || f.online_cot_zh;
  drawSpark(ep, fIdx);
}}

document.getElementById('slider').oninput = e => {{ fIdx = +e.target.value; render(); }};
document.getElementById('btnPlay').onclick = () => {{ playing = !playing; }};
document.getElementById('btnPrev').onclick = () => {{ playing = false; fIdx = Math.max(0, fIdx - 1); render(); }};
document.getElementById('btnNext').onclick = () => {{ playing = false; fIdx = Math.min(+document.getElementById('slider').max, fIdx + 1); render(); }};
function startTimer() {{
  clearInterval(timer);
  timer = setInterval(() => {{
    if (playing) {{
      const mx = +document.getElementById('slider').max;
      fIdx = (fIdx + 1) % (mx + 1);
      render();
    }}
  }}, +document.getElementById('selSpd').value);
}}
document.getElementById('selSpd').onchange = startTimer;
syncEp(); render(); startTimer();
</script>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    torch.set_num_threads(4)
    rows = [json.loads(x) for x in (BM_DIR / "dataset_240.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    npz = np.load(str(BM_DIR / "smolvlm2_240_features.npz"))
    E_full = npz["full"]
    y = np.array([LABEL_TO_IDX[r["label"]] for r in rows], dtype=int)
    groups = [str(r["source_group"]) for r in rows]
    folds = p4c.make_group_folds(groups, y, k=5)
    vis_busy = np.array([bool(r.get("human_visually_busy", False)) for r in rows], dtype=bool)
    S_with = np.stack([extract_causal_state_18d(r) for r in rows])
    S_no = S_with.copy()
    S_no[:, 7] = 1.0

    # Evaluate temporal_diff_vlm (16-D structured visual-temporal decomposition: cur+delta+osc) on Cond A, B, C!
    rep = json.loads((BM_DIR / "phase4_vlm_240_report.json").read_text(encoding="utf-8"))
    m_td_a, pr_td_a, _ = p4c.run_cv_240(S_no, E_full, y, folds, "temporal_diff_vlm")
    m_td_a["visual_busy_false_delegations"] = int(np.sum((pr_td_a == LABEL_TO_IDX["delegate_to_human"]) & vis_busy))
    rep["cond_a_no_cheat_busy_flag"]["temporal_diff_vlm"] = m_td_a

    m_td_b, pr_td_b, _ = p4c.run_cv_240(S_with, E_full, y, folds, "temporal_diff_vlm")
    m_td_b["visual_busy_false_delegations"] = int(np.sum((pr_td_b == LABEL_TO_IDX["delegate_to_human"]) & vis_busy))
    rep["cond_b_with_busy_flag"]["temporal_diff_vlm"] = m_td_b

    # Recompute exact McNemar comparing temporal_diff_vlm vs state_history / blank / M3b on Cond A!
    _, pr_st, _ = p4c.run_cv_240(S_no, None, y, folds, "state_history")
    _, pr_bl, _ = p4c.run_cv_240(S_no, npz["blank"], y, folds, "blank_temporal_diff")
    pr_rl = p4c.strong_temporal_rule_predict(rows, S_no, reveal_human_available=False)
    rep["mcnemar_cond_a_temporal_diff_vs_baselines"] = {
        "M3b_strong_rule": p4c.mcnemar_exact_p(y, pr_td_a, pr_rl),
        "state_history": p4c.mcnemar_exact_p(y, pr_td_a, pr_st),
        "blank_temporal_diff": p4c.mcnemar_exact_p(y, pr_td_a, pr_bl),
    }

    # Add temporal_diff_vlm to Cond C noise & dropout curve!
    levels = [("0cm", 0.0, 0.0), ("2cm", 0.02, 0.0), ("4cm", 0.04, 0.0), ("6cm", 0.06, 0.0), ("4cm+25%drop", 0.04, 0.25)]
    td_folds = []
    sw = np.ones(len(y), dtype=float)
    for tr, va in folds:
        b = train_calibrated_ensemble(S_no[tr], E_full[tr], y[tr], sw[tr], variant="temporal_diff_vlm", seeds=(20261123, 20261124, 20261125), hidden=32, epochs=180)
        td_folds.append((va, b))
    td_curve = []
    for lv_name, sig_m, drop_p in levels:
        n_rep = 1 if (sig_m == 0.0 and drop_p == 0.0) else 5
        f1s = []
        for rep_i in range(n_rep):
            rng = np.random.default_rng(8100 + rep_i * 41 + int(sig_m * 1000) + int(drop_p * 100))
            S_pert = np.stack([extract_causal_state_18d(r, pos_noise_std=sig_m, rng=rng) for r in rows])
            S_pert[:, 7] = 1.0
            if drop_p > 0.0:
                dmask = rng.random(len(y)) < drop_p
                S_pert[dmask, 0:4] = 0.45
                S_pert[dmask, 9:18] = 0.0
            preds = np.zeros(len(y), dtype=int)
            for va, b in td_folds:
                preds[va] = np.argmax(predict_ensemble_proba(b, S_pert[va], E_full[va]), axis=1)
            f1s.append(classification_metrics(y, preds)["macro_f1"])
        td_curve.append({"level": lv_name, "macro_f1": round(float(np.mean(f1s)), 4)})
    rep["cond_c_noise_and_dropout"]["curves"]["temporal_diff_vlm"] = td_curve

    print("temporal_diff_vlm Cond A:", m_td_a["accuracy"], m_td_a["macro_f1"], "vis_busy_false_del=", m_td_a["visual_busy_false_delegations"])
    print("temporal_diff_vlm McNemar vs baselines:", rep["mcnemar_cond_a_temporal_diff_vs_baselines"])
    print("temporal_diff_vlm Cond C noise curve:", [x["macro_f1"] for x in td_curve])

    # Save updated report & rebuild SVG + HTML
    (BM_DIR / "phase4_vlm_240_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    p4c.build_vlm240_svg(rep, BM_DIR / "phase4_vlm_240_benchmark.svg")
    p4c.build_vlm240_html(rep, ROOT / "viewer" / "phase4_vlm_240_benchmark.html")

    # Rebuild clean Ultimate 3D HUD HTML (CoT-inspired structured semantic criterion attribution, zero hallucinated captions!)
    demo_data = json.loads((DEMO_DIR / "demo_hud_scored.json").read_text(encoding="utf-8"))
    for ep in demo_data["episodes"]:
        for f in ep["frames"]:
            f.pop("vlm_scene_caption", None)
    build_clean_hud_html(demo_data, ROOT / "viewer" / "phase4_ultimate_demo_hud.html")
    print("[POLISHED] Updated 240-clip VLM report + clean CoT-inspired Structured Semantic Criterion HUD!")


if __name__ == "__main__":
    main()
