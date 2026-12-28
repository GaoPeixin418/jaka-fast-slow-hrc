"""Phase 2: Safety-Aware Residual PPO Training, Export, and Held-Out Paired Evaluation.

Trains a 3-D Cartesian residual PPO policy (2x64 Tanh MLP) on top of IK guidance
inside the repaired PredictiveSafetyShield + SelfCollisionAwareIK loop, exports
a deterministic zero-dependency NumPy actor (.npz), and runs a strictly paired
60-episode unseen-seed benchmark comparing:
  - Baseline: IK + Predictive Safety Shield (zero residual)
  - Ours:     IK + Safety-Aware Residual PPO + Predictive Safety Shield
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.residual_rl_env import (
    NumpyResidualActor,
    ResidualFastControlEnv,
)


CFG_PATH = ROOT / "configs" / "paper_base.yaml"
OUT_DIR = ROOT / "experiments" / "phase2_residual_rl_v2"
MODEL_DIR = ROOT / "models"
RESIDUAL_SCALE = 0.015
MAX_STEPS = 320


def make_env_fn(profile: str, seed: int, residual_scale: float = RESIDUAL_SCALE):
    def _init():
        return ResidualFastControlEnv(
            CFG_PATH,
            profile=profile,
            residual_scale=residual_scale,
            max_steps=MAX_STEPS,
            seed=seed,
        )
    return _init


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 4000, seed: int = 2026) -> dict[str, float]:
    arr = np.asarray(diffs, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_perm": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Exact/Monte-Carlo two-sided paired sign-flip permutation test
    signs = rng.choice([-1.0, 1.0], size=(n_boot, arr.size))
    perm_means = np.abs((signs * arr[None, :]).mean(axis=1))
    obs_abs = abs(float(arr.mean()))
    p_val = float((np.sum(perm_means >= obs_abs - 1e-12) + 1) / (n_boot + 1))
    return {
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 5),
        "ci_low": round(float(lo), 5),
        "ci_high": round(float(hi), 5),
        "p_perm": round(p_val, 5),
    }


def evaluate_policy_episode(
    env: ResidualFastControlEnv,
    seed: int,
    profile: str,
    actor: NumpyResidualActor | None,
    record_frames: bool = False,
) -> dict[str, Any]:
    obs, _ = env.reset(seed=seed, options={"profile": profile})
    done = False
    min_h_clear = float("inf")
    min_s_clear = float("inf")
    shield_steps = 0
    retreat_steps = 0
    acc_list = []
    jerk_list = []
    res_norms = []
    frames = []
    steps = 0
    while not done:
        if actor is None:
            act = np.zeros(3, dtype=np.float32)
        else:
            act = actor.predict(obs)
        obs, reward, term, trunc, info = env.step(act)
        steps += 1
        min_h_clear = min(min_h_clear, info["human_clearance"])
        min_s_clear = min(min_s_clear, info["self_clearance"])
        shield_steps += int(info["shield_triggered"])
        retreat_steps += int(info["active_retreat"])
        acc_list.append(info["acc_norm"])
        jerk_list.append(info["jerk_norm"])
        res_norms.append(info["residual_norm"])
        if record_frames and (steps % 2 == 0 or term or trunc):
            ob = info["obstacle"]
            frames.append({
                "t": round(steps * env.dt, 3),
                "stage": info["stage"],
                "h_clear": round(info["human_clearance"], 4),
                "s_clear": round(info["self_clearance"], 4),
                "intervention": info["intervention"],
                "links": np.round(info["links"], 4).tolist(),
                "human_center": np.round(ob.position, 4).tolist(),
                "human_axis": np.round(ob.axis, 4).tolist(),
                "target": np.round(info["target_pos"], 4).tolist(),
                "carried": bool(info["carried"]),
            })
        done = term or trunc

    return {
        "seed": seed,
        "profile": profile,
        "success": int(info["success"]),
        "collision": int(info["collision"]),
        "missed": int(info["missed"]),
        "steps": steps,
        "duration_s": round(steps * env.dt, 3),
        "min_human_clearance_m": round(min_h_clear, 5),
        "min_self_clearance_m": round(min_s_clear, 5),
        "passed_clearance_gate": int(min_h_clear >= 0.080 and min_s_clear >= 0.035),
        "shield_steps": shield_steps,
        "retreat_steps": retreat_steps,
        "mean_acc": round(float(np.mean(acc_list)), 4),
        "mean_jerk": round(float(np.mean(jerk_list)), 4),
        "mean_residual_norm": round(float(np.mean(res_norms)), 5),
        "frames": frames,
    }


def build_svg_summary(profile_stats: dict[str, Any], out_svg: Path) -> None:
    """Create a crisp publication-ready vector SVG comparing IK+Safety vs IK+ResidualPPO+Safety."""
    profs = ["clear", "shared_crossing", "dynamic_corridor"]
    labels = ["Clear", "Shared Crossing", "Dynamic Corridor"]
    panels = [
        ("Task Success Rate (%)", "success_rate_pct", 100.0, False),
        ("Safety Shield Steps / Ep", "shield_steps_mean", None, True),
        ("Active Retreat Steps / Ep", "retreat_steps_mean", None, True),
        ("Mean Trajectory Jerk (m/s³)", "jerk_mean", None, True),
    ]
    W, H = 960, 460
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#1e293b} .ttl{font-size:13px;font-weight:700} .ax{font-size:11px;fill:#475569} .val{font-size:10px;font-weight:600}</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="480" y="24" text-anchor="middle" style="font-size:16px;font-weight:700">Phase 2 Paired Evaluation (N=60 Unseen Seeds): IK+Safety vs. IK+Residual PPO+Safety</text>',
        '<rect x="330" y="34" width="12" height="10" fill="#94a3b8"/><text x="348" y="43" class="ax">IK + Safety (Zero Residual)</text>',
        '<rect x="520" y="34" width="12" height="10" fill="#2563eb"/><text x="538" y="43" class="ax">IK + Residual PPO + Safety (Ours)</text>',
    ]
    for pi, (title, key, fixed_max, lower_better) in enumerate(panels):
        col = pi % 2
        row = pi // 2
        x0 = 55 + col * 465
        y0 = 65 + row * 195
        pw, ph = 395, 145
        svg.append(f'<text x="{x0 + pw/2}" y="{y0 + 12}" text-anchor="middle" class="ttl">{title}</text>')
        svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#cbd5e1" stroke-width="1"/>')
        svg.append(f'<line x1="{x0}" y1="{y0+22}" x2="{x0}" y2="{y0+ph}" stroke="#cbd5e1" stroke-width="1"/>')

        vals_b = [profile_stats[p]["baseline"][key] for p in profs]
        vals_o = [profile_stats[p]["ours"][key] for p in profs]
        ymax = fixed_max if fixed_max else max(max(vals_b + vals_o) * 1.18, 1.0)
        bar_h_max = ph - 32
        for i, (lbl, vb, vo) in enumerate(zip(labels, vals_b, vals_o)):
            gx = x0 + 35 + i * 125
            hb = bar_h_max * (vb / ymax)
            ho = bar_h_max * (vo / ymax)
            svg.append(f'<rect x="{gx}" y="{y0+ph-hb:.1f}" width="32" height="{hb:.1f}" fill="#94a3b8" rx="3"/>')
            svg.append(f'<rect x="{gx+38}" y="{y0+ph-ho:.1f}" width="32" height="{ho:.1f}" fill="#2563eb" rx="3"/>')
            svg.append(f'<text x="{gx+16}" y="{y0+ph-hb-4:.1f}" text-anchor="middle" class="val">{vb:.1f}</text>')
            svg.append(f'<text x="{gx+54}" y="{y0+ph-ho-4:.1f}" text-anchor="middle" class="val" fill="#1d4ed8">{vo:.1f}</text>')
            svg.append(f'<text x="{gx+35}" y="{y0+ph+15}" text-anchor="middle" class="ax">{lbl}</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def build_html_viewer(summary: dict[str, Any], demo_pairs: list[dict[str, Any]], out_html: Path) -> None:
    payload = json.dumps({"summary": summary, "demos": demo_pairs}, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>阶段2对照：IK+Safety vs IK+Residual PPO+Safety 同种子双屏回放</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ background: #1e293b; padding: 14px 20px; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; }}
  h1 {{ margin: 0; font-size: 18px; }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 14px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 14px; }}
  h2 {{ margin: 0 0 10px; font-size: 15px; color: #93c5fd; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 6px 8px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #94a3b8; }}
  .good {{ color: #86efac; font-weight: 700; }}
  .dual {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 900px) {{ .dual {{ grid-template-columns: 1fr; }} }}
  canvas {{ width: 100%; height: 340px; background: #020617; border: 1px solid #334155; border-radius: 8px; }}
  .controls {{ display: flex; align-items: center; gap: 10px; margin: 10px 0; flex-wrap: wrap; }}
  button {{ background: #2563eb; color: #fff; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  button.tab {{ background: #0f172a; border: 1px solid #334155; color: #e2e8f0; }}
  button.tab.active {{ background: #0c4a6e; border-color: #38bdf8; }}
  input[type=range] {{ flex: 1; min-width: 180px; }}
  .meta {{ display: flex; justify-content: space-between; font-size: 12px; color: #cbd5e1; margin-top: 6px; }}
</style>
</head>
<body>
<header>
  <h1>阶段 2 验证：安全感知残差 PPO 快系统同种子双屏对照（N=60 未见种子）</h1>
  <span style="color:#86efac;font-weight:700" id="hdrStat"></span>
</header>
<div class="wrap">
  <div class="card">
    <h2>1. 60 个未见独立种子严格配对统计表（IK+Safety vs IK+Residual PPO+Safety）</h2>
    <table id="statTable"></table>
  </div>
  <div class="card">
    <h2>2. 典型同种子双屏同步回放（完全相同的外生人手轨迹）</h2>
    <div id="demoTabs" class="controls"></div>
    <div class="dual">
      <div>
        <div style="font-size:13px;font-weight:700;color:#cbd5e1;margin-bottom:4px;">左：纯 IK + Safety 基线（零残差）</div>
        <canvas id="cBase" width="520" height="340"></canvas>
        <div class="meta" id="mBase"></div>
      </div>
      <div>
        <div style="font-size:13px;font-weight:700;color:#38bdf8;margin-bottom:4px;">右：IK + Safety-Aware Residual PPO + Safety（本文方法）</div>
        <canvas id="cOurs" width="520" height="340"></canvas>
        <div class="meta" id="mOurs"></div>
      </div>
    </div>
    <div class="controls">
      <button id="playBtn">播放 / 暂停</button>
      <input type="range" id="slider" min="0" max="1" value="0"/>
      <span id="timeLbl" style="min-width:90px;">t = 0.00 s</span>
    </div>
  </div>
</div>
<script>
const D = {payload};
const ov = D.summary.overall;
document.getElementById('hdrStat').textContent = `总成功率: ${{ov.baseline.success_rate_pct.toFixed(1)}}% → ${{ov.ours.success_rate_pct.toFixed(1)}}% | 碰撞: ${{ov.ours.collision_count}}/60 | 安全干预: ${{ov.baseline.shield_steps_mean.toFixed(1)}} → ${{ov.ours.shield_steps_mean.toFixed(1)}}`;

let rows = `<tr><th>场景档位 (N)</th><th>基线成功率</th><th>本文成功率</th><th>碰撞数(基/本)</th><th>最小净空(基/本)</th><th>安全干预步(基→本)</th><th>主动外撤步(基→本)</th><th>平均Jerk(基→本)</th><th>配对差p值(成功/干预)</th></tr>`;
['clear','shared_crossing','dynamic_corridor','overall'].forEach(k => {{
  const s = k === 'overall' ? D.summary.overall : D.summary.by_profile[k];
  rows += `<tr>
    <td><b>${{k}}</b> (${{s.n}})</td>
    <td>${{s.baseline.success_rate_pct.toFixed(1)}}%</td>
    <td class="good">${{s.ours.success_rate_pct.toFixed(1)}}%</td>
    <td>${{s.baseline.collision_count}} / ${{s.ours.collision_count}}</td>
    <td>${{s.baseline.min_clearance_mean.toFixed(3)}} / ${{s.ours.min_clearance_mean.toFixed(3)}} m</td>
    <td>${{s.baseline.shield_steps_mean.toFixed(1)}} → <span class="good">${{s.ours.shield_steps_mean.toFixed(1)}}</span></td>
    <td>${{s.baseline.retreat_steps_mean.toFixed(1)}} → <span class="good">${{s.ours.retreat_steps_mean.toFixed(1)}}</span></td>
    <td>${{s.baseline.jerk_mean.toFixed(1)}} → <span class="good">${{s.ours.jerk_mean.toFixed(1)}}</span></td>
    <td>p=${{s.paired_diff.success.p_perm.toFixed(4)}} / p=${{s.paired_diff.shield_steps.p_perm.toFixed(4)}}</td>
  </tr>`;
}});
document.getElementById('statTable').innerHTML = rows;

let cur = 0, fi = 0, playing = true;
const tabs = document.getElementById('demoTabs');
D.demos.forEach((dm, i) => {{
  const b = document.createElement('button');
  b.className = 'tab' + (i===0?' active':'');
  b.textContent = `${{dm.profile}} seed=${{dm.seed}} (基线:${{dm.base.success?'成功':'超时'}} vs 本文:${{dm.ours.success?'成功':'超时'}})`;
  b.onclick = () => {{ cur=i; fi=0; document.querySelectorAll('.tab').forEach((x,j)=>x.classList.toggle('active', j===i)); syncMax(); draw(); }};
  tabs.appendChild(b);
}});
const slider = document.getElementById('slider');
slider.oninput = () => {{ fi = +slider.value; draw(); }};
document.getElementById('playBtn').onclick = () => {{ playing = !playing; }};
function syncMax() {{
  const dm = D.demos[cur];
  slider.max = Math.max(dm.base.frames.length, dm.ours.frames.length) - 1;
}}
function drawScene(canvas, fr, accent) {{
  const ctx = canvas.getContext('2d'), W = canvas.width, H = canvas.height;
  ctx.clearRect(0,0,W,H);
  const mapPt = (p) => [(p[0] + 0.15) / 1.05 * W, (1.0 - (p[1] + 1.60) / 1.10) * H];
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  for (let i=0;i<=5;i++) {{ ctx.beginPath(); ctx.moveTo(0,H*i/5); ctx.lineTo(W,H*i/5); ctx.stroke(); ctx.beginPath(); ctx.moveTo(W*i/5,0); ctx.lineTo(W*i/5,H); ctx.stroke(); }}
  const [x1,y1] = mapPt([-0.15,-0.95,0.15]), [x2,y2] = mapPt([0.85,-1.09,0.15]);
  ctx.fillStyle = 'rgba(148,163,184,0.15)'; ctx.fillRect(x1,y1,x2-x1,y2-y1);
  const [bx,by] = mapPt([0.10,-0.82,0.17]); ctx.strokeStyle='#f472b6'; ctx.strokeRect(bx-14,by-14,28,28);

  // Human capsule
  const hc = fr.human_center, ax = fr.human_axis;
  const [hx1,hy1] = mapPt([hc[0]-0.17*ax[0], hc[1]-0.17*ax[1], hc[2]-0.17*ax[2]]);
  const [hx2,hy2] = mapPt([hc[0]+0.17*ax[0], hc[1]+0.17*ax[1], hc[2]+0.17*ax[2]]);
  ctx.strokeStyle = '#facc15'; ctx.lineWidth = 14; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(hx1,hy1); ctx.lineTo(hx2,hy2); ctx.stroke();

  // Target
  const [tx,ty] = mapPt(fr.target);
  ctx.fillStyle = fr.carried ? '#22c55e' : '#ef4444';
  ctx.beginPath(); ctx.arc(tx,ty,7,0,6.28); ctx.fill();

  // Robot
  ctx.strokeStyle = accent; ctx.lineWidth = 5;
  ctx.beginPath();
  fr.links.forEach((p,idx)=>{{ const [rx,ry]=mapPt(p); if(idx===0) ctx.moveTo(rx,ry); else ctx.lineTo(rx,ry); }});
  ctx.stroke();
  const [ex,ey] = mapPt(fr.links[fr.links.length-1]);
  ctx.fillStyle = fr.intervention==='none' ? '#22c55e' : '#f97316';
  ctx.beginPath(); ctx.arc(ex,ey,6,0,6.28); ctx.fill();
}}
function draw() {{
  const dm = D.demos[cur];
  const fb = dm.base.frames[Math.min(fi, dm.base.frames.length-1)];
  const fo = dm.ours.frames[Math.min(fi, dm.ours.frames.length-1)];
  slider.value = fi;
  document.getElementById('timeLbl').textContent = `t = ${{Math.max(fb.t, fo.t).toFixed(2)}} s`;
  drawScene(document.getElementById('cBase'), fb, '#94a3b8');
  drawScene(document.getElementById('cOurs'), fo, '#38bdf8');
  document.getElementById('mBase').innerHTML = `<span>阶段:${{fb.stage}} | 干预:${{fb.intervention}}</span><span>净空:${{fb.h_clear.toFixed(3)}}m | 总外撤:${{dm.base.retreat_steps}}步 | 结果:${{dm.base.success?'成功('+dm.base.duration_s+'s)':'超时'}}</span>`;
  document.getElementById('mOurs').innerHTML = `<span>阶段:${{fo.stage}} | 干预:${{fo.intervention}}</span><span>净空:${{fo.h_clear.toFixed(3)}}m | 总外撤:${{dm.ours.retreat_steps}}步 | 结果:${{dm.ours.success?'成功('+dm.ours.duration_s+'s)':'超时'}}</span>`;
}}
syncMax(); draw();
setInterval(()=>{{ if(!playing) return; const mx=+slider.max; fi=(fi+1)%(mx+1); draw(); }}, 70);
</script>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def summarize_pairs(base_eps: list[dict], ours_eps: list[dict]) -> dict[str, Any]:
    def _agg(eps):
        return {
            "success_rate_pct": round(100.0 * float(np.mean([e["success"] for e in eps])), 2),
            "collision_count": int(sum(e["collision"] for e in eps)),
            "clearance_gate_pass_pct": round(100.0 * float(np.mean([e["passed_clearance_gate"] for e in eps])), 2),
            "min_clearance_mean": round(float(np.mean([e["min_human_clearance_m"] for e in eps])), 4),
            "min_clearance_worst": round(float(np.min([e["min_human_clearance_m"] for e in eps])), 4),
            "min_self_clearance_worst": round(float(np.min([e["min_self_clearance_m"] for e in eps])), 4),
            "shield_steps_mean": round(float(np.mean([e["shield_steps"] for e in eps])), 2),
            "retreat_steps_mean": round(float(np.mean([e["retreat_steps"] for e in eps])), 2),
            "acc_mean": round(float(np.mean([e["mean_acc"] for e in eps])), 2),
            "jerk_mean": round(float(np.mean([e["mean_jerk"] for e in eps])), 2),
            "duration_mean_s": round(float(np.mean([e["duration_s"] for e in eps])), 2),
        }

    return {
        "n": len(base_eps),
        "baseline": _agg(base_eps),
        "ours": _agg(ours_eps),
        "paired_diff": {
            "success": paired_bootstrap_ci(np.array([o["success"] - b["success"] for b, o in zip(base_eps, ours_eps)])),
            "shield_steps": paired_bootstrap_ci(np.array([o["shield_steps"] - b["shield_steps"] for b, o in zip(base_eps, ours_eps)])),
            "retreat_steps": paired_bootstrap_ci(np.array([o["retreat_steps"] - b["retreat_steps"] for b, o in zip(base_eps, ours_eps)])),
            "min_clearance": paired_bootstrap_ci(np.array([o["min_human_clearance_m"] - b["min_human_clearance_m"] for b, o in zip(base_eps, ours_eps)])),
            "jerk": paired_bootstrap_ci(np.array([o["mean_jerk"] - b["mean_jerk"] for b, o in zip(base_eps, ours_eps)])),
            "duration_s": paired_bootstrap_ci(np.array([o["duration_s"] - b["duration_s"] for b, o in zip(base_eps, ours_eps)])),
        },
    }


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 8 parallel workers: mix of shared_crossing (4) + dynamic_corridor (3) + clear (1)
    # Ensures policy handles BOTH proactive crossing avoidance AND zero-overhead clear speed!
    env_profiles = [
        "shared_crossing", "shared_crossing", "shared_crossing", "shared_crossing",
        "dynamic_corridor", "dynamic_corridor", "dynamic_corridor", "clear",
    ]
    vec_env = SubprocVecEnv([make_env_fn(p, seed=2000 + i) for i, p in enumerate(env_profiles)])

    torch.set_num_threads(4)
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh),
        seed=20261127,
        device="cpu",
        verbose=1,
    )

    # Continuous training (229,376 steps ~ 340s on 8 workers)
    total_steps = 229376
    print(f"[TRAIN] Starting Task-First Safety-Aware Residual PPO v2 for {total_steps} steps on {len(env_profiles)} workers...")
    model.learn(total_timesteps=total_steps)
    vec_env.close()
    train_s = time.time() - t_start
    print(f"[TRAIN] Completed in {train_s:.1f}s")

    zip_path = MODEL_DIR / "residual_ppo_fast_agent_v2.zip"
    npz_path = MODEL_DIR / "residual_ppo_fast_actor_v2.npz"
    model.save(str(zip_path))
    actor_sha = NumpyResidualActor.export_from_sb3_ppo(model, npz_path, residual_scale=RESIDUAL_SCALE)

    # Verify exported NumPy actor matches PyTorch deterministic policy output
    actor = NumpyResidualActor(npz_path)
    test_obs = np.random.default_rng(7).normal(0, 0.3, size=(16, 27)).astype(np.float32)
    max_export_diff = 0.0
    for x in test_obs:
        a_pt, _ = model.predict(x, deterministic=True)
        a_np = actor.predict(x)
        max_export_diff = max(max_export_diff, float(np.max(np.abs(np.clip(a_pt, -1, 1) - a_np))))
    print(f"[EXPORT] sha256={actor_sha[:16]}... max_diff={max_export_diff:.2e}")
    assert max_export_diff < 1e-5, f"Actor export mismatch: {max_export_diff}"

    # Lock model provenance before untouched held-out test evaluation (seeds 16000-16059)
    lock_doc = {
        "version": "v2_task_first_safety_aware",
        "model_zip": str(zip_path),
        "actor_npz": str(npz_path),
        "actor_sha256": actor_sha,
        "residual_scale": RESIDUAL_SCALE,
        "total_timesteps": total_steps,
        "train_seconds": round(train_s, 2),
        "max_export_diff": max_export_diff,
        "held_out_eval_seeds": {"clear": "16000-16019", "shared_crossing": "16020-16039", "dynamic_corridor": "16040-16059"},
    }
    (MODEL_DIR / "residual_ppo_lock_v2.json").write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")

    # Strictly paired held-out evaluation on completely untouched seeds (60 unseen seeds: 20 per profile)
    eval_env = ResidualFastControlEnv(CFG_PATH, profile="dynamic_corridor", residual_scale=RESIDUAL_SCALE, max_steps=MAX_STEPS)
    eval_spec = [
        ("clear", list(range(16000, 16020))),
        ("shared_crossing", list(range(16020, 16040))),
        ("dynamic_corridor", list(range(16040, 16060))),
    ]
    by_profile = {}
    all_base, all_ours = [], []
    demo_pairs = []

    for prof, seeds in eval_spec:
        b_list, o_list = [], []
        for si, sd in enumerate(seeds):
            rec = si < 2  # Record 2 representative side-by-side replays per profile
            rb = evaluate_policy_episode(eval_env, sd, prof, actor=None, record_frames=rec)
            ro = evaluate_policy_episode(eval_env, sd, prof, actor=actor, record_frames=rec)
            if rec:
                demo_pairs.append({"profile": prof, "seed": sd, "base": rb, "ours": ro})
            b_list.append({k: v for k, v in rb.items() if k != "frames"})
            o_list.append({k: v for k, v in ro.items() if k != "frames"})
        by_profile[prof] = summarize_pairs(b_list, o_list)
        all_base.extend(b_list)
        all_ours.extend(o_list)

    # Also prioritize showing a demo where baseline timed out and ours succeeded (if any)
    overall = summarize_pairs(all_base, all_ours)
    summary = {
        "model_lock": lock_doc,
        "by_profile": by_profile,
        "overall": overall,
        "raw_episodes": {"baseline": all_base, "ours": all_ours},
    }
    (OUT_DIR / "phase2_eval_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    build_svg_summary(by_profile, OUT_DIR / "phase2_rl_comparison.svg")

    html_path = ROOT / "viewer" / "phase2_rl_comparison.html"
    build_html_viewer({"by_profile": by_profile, "overall": overall}, demo_pairs, html_path)
    (ROOT / "viewer" / "打开阶段2残差RL对比.cmd").write_text(
        '@echo off\r\nstart "" "%~dp0phase2_rl_comparison.html"\r\n', encoding="utf-8"
    )

    print("\n=== PHASE 2 HELD-OUT PAIRED RESULTS (N=60 UNSEEN SEEDS) ===")
    for k in ["clear", "shared_crossing", "dynamic_corridor", "overall"]:
        s = overall if k == "overall" else by_profile[k]
        b, o, pd = s["baseline"], s["ours"], s["paired_diff"]
        print(
            f"{k:18s} (N={s['n']:2d}) | succ: {b['success_rate_pct']:5.1f}% -> {o['success_rate_pct']:5.1f}% (p={pd['success']['p_perm']:.4f}) "
            f"| col: {b['collision_count']}->{o['collision_count']} | clr: {b['min_clearance_mean']:.3f}->{o['min_clearance_mean']:.3f}m "
            f"| shield: {b['shield_steps_mean']:5.1f}->{o['shield_steps_mean']:5.1f} (p={pd['shield_steps']['p_perm']:.4f}) "
            f"| retreat: {b['retreat_steps_mean']:5.1f}->{o['retreat_steps_mean']:5.1f} "
            f"| jerk: {b['jerk_mean']:5.1f}->{o['jerk_mean']:5.1f} (p={pd['jerk']['p_perm']:.4f})"
        )


if __name__ == "__main__":
    main()
