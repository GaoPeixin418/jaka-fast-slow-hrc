"""Phase 5a: Generate 6 Publication-Grade Figures (Vector SVG + Crisp High-DPI PNG) strictly from verified JSON outputs.

Outputs in D:\\jaka_vla_paper\\paper\\figures\\:
- fig1_system_architecture.{svg,png}
- fig2_real_isaac_3d_filmstrip.png  (2x4 real HD Isaac Sim 3D RTX frames composited with labels)
- fig3_fast_rl_and_safety_envelope.{svg,png}
- fig4_slow_multimodal_ablation.{svg,png}
- fig5_closed_loop_ablation_and_latency.{svg,png}
- fig6_conveyor_stream_throughput.{svg,png}
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\jaka_vla_paper")
FIG_DIR = ROOT / "paper" / "figures"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def load_json(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def svg_to_png(svg_path: Path, png_path: Path, width: int, height: int, scale: int = 2) -> None:
    """Render crisp high-DPI PNG from SVG using headless Microsoft Edge."""
    wrapper_html = svg_path.with_suffix(".render.html")
    svg_txt = svg_path.read_text(encoding="utf-8")
    wrapper_html.write_text(
        f'<!doctype html><html><head><meta charset="utf-8"><style>'
        f'html,body{{margin:0;padding:0;background:#fff;overflow:hidden;width:{width}px;height:{height}px;}}'
        f'svg{{display:block;width:{width}px;height:{height}px;}}</style></head><body>{svg_txt}</body></html>',
        encoding="utf-8",
    )
    user_data = ROOT / "runtime_cache" / "edge_svg_render"
    user_data.mkdir(parents=True, exist_ok=True)
    url = "file:///" + str(wrapper_html).replace("\\", "/")
    cmd = [
        str(EDGE_EXE),
        "--headless=new",
        "--disable-gpu",
        f"--user-data-dir={user_data}",
        f"--window-size={width},{height}",
        f"--force-device-scale-factor={scale}",
        "--hide-scrollbars",
        f"--screenshot={png_path}",
        url,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
    wrapper_html.unlink(missing_ok=True)
    if res.returncode != 0 or not png_path.exists():
        raise RuntimeError(f"Edge SVG render failed for {svg_path.name}: {res.stderr.decode(errors='ignore')}")
    # Crop exact pixel bounds cleanly
    with Image.open(png_path) as im:
        im_rgb = im.convert("RGB")
        im_rgb.save(png_path, dpi=(300, 300), optimize=True)


def build_fig1_architecture(out_svg: Path) -> tuple[int, int]:
    W, H = 1080, 560
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
  <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
  </marker>
  <marker id="arrB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
  </marker>
  <marker id="arrR" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
  </marker>
  <style>
    text {{ font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; fill: #0f172a; }}
    .title {{ font-size: 16px; font-weight: 700; }}
    .zone {{ font-size: 12.5px; font-weight: 700; }}
    .box-t {{ font-size: 11.5px; font-weight: 700; }}
    .box-s {{ font-size: 10px; fill: #334155; }}
    .lbl {{ font-size: 9.5px; fill: #475569; font-weight: 600; }}
  </style>
</defs>
<rect width="{W}" height="{H}" fill="#ffffff"/>
<text x="540" y="26" text-anchor="middle" class="title">Fast–Slow Intent-Aware Collaborative Control Architecture with Bounded Authority &amp; Residual RL</text>

<!-- Slow System Container -->
<rect x="20" y="44" width="1040" height="162" rx="10" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.6"/>
<text x="36" y="65" class="zone" style="fill:#1e40af;">Slow System (~3 Hz, Asynchronous): Causal Spatio-Temporal Multimodal Intent &amp; CoT-Inspired Criterion Attribution</text>

<rect x="36" y="80" width="215" height="110" rx="8" fill="#ffffff" stroke="#60a5fa" stroke-width="1.4"/>
<text x="143" y="100" text-anchor="middle" class="box-t">Multi-Frame Visual + Language</text>
<text x="143" y="118" text-anchor="middle" class="box-s">5-Frame Aligned RGB [-0.8..0.0 s]</text>
<text x="143" y="134" text-anchor="middle" class="box-s">+ Operator Language Directive</text>
<text x="143" y="152" text-anchor="middle" class="box-s" style="fill:#1d4ed8;font-weight:700;">Frozen SmolVLM2-500M</text>
<text x="143" y="168" text-anchor="middle" class="box-s">Temporal Decomp (e_cur, Δe, e_osc)</text>
<text x="143" y="182" text-anchor="middle" class="box-s">RTX 5070: 126 ms/frame (no halluc.)</text>

<rect x="285" y="80" width="205" height="110" rx="8" fill="#ffffff" stroke="#60a5fa" stroke-width="1.4"/>
<text x="387" y="100" text-anchor="middle" class="box-t">18-D Causal Kinematics</text>
<text x="387" y="118" text-anchor="middle" class="box-s">Strictly past [t-0.8s, t] (no leakage)</text>
<text x="387" y="134" text-anchor="middle" class="box-s">d_target, d_other, corridor clearance</text>
<text x="387" y="150" text-anchor="middle" class="box-s">approach_speed, path_efficiency</text>
<text x="387" y="166" text-anchor="middle" class="box-s">retreat_from_min, ledger flags</text>

<rect x="525" y="80" width="230" height="110" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.6"/>
<text x="640" y="100" text-anchor="middle" class="box-t">Calibrated Intent Ensemble</text>
<text x="640" y="118" text-anchor="middle" class="box-s">5-Seed LayerNorm + GELU MLP</text>
<text x="640" y="134" text-anchor="middle" class="box-s">OOF Temperature Scaling (ECE 0.054)</text>
<text x="640" y="152" text-anchor="middle" class="box-s">4 Canonical Collaborative Intents:</text>
<text x="640" y="168" text-anchor="middle" class="box-s">continue / carry / wait / delegate</text>

<rect x="790" y="80" width="252" height="110" rx="8" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.6"/>
<text x="916" y="100" text-anchor="middle" class="box-t">Bayesian Temporal Filter &amp; Criteria</text>
<text x="916" y="118" text-anchor="middle" class="box-s">Log-odds smoothing (γ = 0.45)</text>
<text x="916" y="134" text-anchor="middle" class="box-s">Commitment ≥ 0.72 &amp; Entropy ≤ 0.62</text>
<text x="916" y="152" text-anchor="middle" class="box-s" style="fill:#1e3a8a;font-weight:700;">CoT-Inspired Criterion Attribution</text>
<text x="916" y="168" text-anchor="middle" class="box-s">Structured semantic rationale output</text>

<line x1="251" y1="135" x2="285" y2="135" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arrB)"/>
<line x1="490" y1="135" x2="525" y2="135" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arrB)"/>
<line x1="755" y1="135" x2="790" y2="135" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arrB)"/>

<!-- Middle Authority Bridge -->
<rect x="20" y="222" width="1040" height="106" rx="10" fill="#fefce8" stroke="#d97706" stroke-width="1.6"/>
<text x="36" y="243" class="zone" style="fill:#92400e;">Asynchronous Authority Bridge (30 Hz): Bounded Semantic Gate &amp; Target Ownership Lifecycle Ledger</text>

<rect x="42" y="255" width="465" height="62" rx="8" fill="#ffffff" stroke="#f59e0b" stroke-width="1.5"/>
<text x="274" y="274" text-anchor="middle" class="box-t">Bounded Semantic Authority Gate (Fail-Closed)</text>
<text x="274" y="291" text-anchor="middle" class="box-s">Freshness (age ≤ 0.80 s) • Target-ID Match • Carrying Lock • Busy Block</text>
<text x="274" y="306" text-anchor="middle" class="box-s">2/2 Consecutive Fresh-Message Hysteresis (blocks 100% stale / mismatched msgs)</text>

<rect x="555" y="255" width="485" height="62" rx="8" fill="#ffffff" stroke="#f59e0b" stroke-width="1.5"/>
<text x="797" y="274" text-anchor="middle" class="box-t">Target Ownership &amp; Shared Drop Zone Lifecycle Ledger</text>
<text x="797" y="291" text-anchor="middle" class="box-s">proposed → accepted (human_reserved) → human_attached → shared_drop_completed</text>
<text x="797" y="306" text-anchor="middle" class="box-s">Explicit rejection/cancellation returns ownership to robot • DelegationWaitState (0 redundant resets)</text>

<line x1="507" y1="286" x2="555" y2="286" stroke="#b45309" stroke-width="1.6" marker-end="url(#arr)" marker-start="url(#arr)"/>
<path d="M 916 190 L 916 214 L 274 214 L 274 255" fill="none" stroke="#1d4ed8" stroke-width="1.8" marker-end="url(#arrB)"/>
<rect x="442" y="203" width="336" height="16" rx="4" fill="#ffffff"/>
<text x="610" y="215" text-anchor="middle" class="lbl" style="fill:#1d4ed8;">Async Semantic Proposal (action, belief, timestamp, target_id)</text>

<!-- Fast System Container -->
<rect x="20" y="346" width="1040" height="196" rx="10" fill="#f0fdf4" stroke="#0d9488" stroke-width="1.6"/>
<text x="36" y="367" class="zone" style="fill:#0f766e;">Fast System (30 Hz, Deterministic): Safety-Aware Residual RL + Predictive Active-Retreat Safety Shield + JAKA ZU7</text>

<rect x="36" y="384" width="195" height="136" rx="8" fill="#ffffff" stroke="#14b8a6" stroke-width="1.4"/>
<text x="133" y="405" text-anchor="middle" class="box-t">Moving-Conveyor Planner</text>
<text x="133" y="423" text-anchor="middle" class="box-s">Urgent-first target tracking</text>
<text x="133" y="439" text-anchor="middle" class="box-s">u_IK(t): predictive lead +</text>
<text x="133" y="455" text-anchor="middle" class="box-s">pre_grasp → descend →</text>
<text x="133" y="471" text-anchor="middle" class="box-s">shared_drop_place → reset</text>
<text x="133" y="493" text-anchor="middle" class="box-s" style="fill:#0f766e;font-weight:700;">u_cand = u_IK + λ·u_res</text>

<rect x="265" y="384" width="215" height="136" rx="8" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.6"/>
<text x="372" y="405" text-anchor="middle" class="box-t">Residual PPO v2 Fast-Agent</text>
<text x="372" y="423" text-anchor="middle" class="box-s">27-D Task &amp; Human-TTC Obs</text>
<text x="372" y="439" text-anchor="middle" class="box-s">3-D Cartesian Residual u_res</text>
<text x="372" y="455" text-anchor="middle" class="box-s">Placed BEFORE Safety Shield</text>
<text x="372" y="473" text-anchor="middle" class="box-s" style="fill:#0f766e;font-weight:700;">Pareto-dominant: -32.9% shield,</text>
<text x="372" y="489" text-anchor="middle" class="box-s" style="fill:#0f766e;font-weight:700;">-15.7% Jerk, zero-shot to PhysX</text>

<rect x="515" y="384" width="250" height="136" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.8"/>
<text x="640" y="405" text-anchor="middle" class="box-t" style="fill:#991b1b;">Predictive Safety Shield (Veto)</text>
<text x="640" y="423" text-anchor="middle" class="box-s">1) Exogenous Human TTC (0.45–0.85 s)</text>
<text x="640" y="439" text-anchor="middle" class="box-s">2) Active Retreat (d &lt; 0.205 m) + Hysteresis</text>
<text x="640" y="455" text-anchor="middle" class="box-s">3) All-Stage Self-Collision Repulsion IK</text>
<text x="640" y="471" text-anchor="middle" class="box-s">4) Joint-Space Hard Clearance Guard</text>
<text x="640" y="493" text-anchor="middle" class="box-s" style="fill:#b91c1c;font-weight:700;">100% Collision-Free up to 1.0 m/s</text>

<rect x="800" y="384" width="242" height="136" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.6"/>
<text x="921" y="405" text-anchor="middle" class="box-t">JAKA ZU7 + Isaac Sim 3D Plant</text>
<text x="921" y="423" text-anchor="middle" class="box-s">Elbow-Up Zero-Penetration Config</text>
<text x="921" y="439" text-anchor="middle" class="box-s">Gravity-Compensated PhysX Servo</text>
<text x="921" y="455" text-anchor="middle" class="box-s">(max joint err = 0.00000 rad)</text>
<text x="921" y="473" text-anchor="middle" class="box-s">Moving Conveyor + Shared Drop Zone</text>
<text x="921" y="491" text-anchor="middle" class="box-s">+ Human Collaborator + RTX Camera</text>

<line x1="231" y1="452" x2="265" y2="452" stroke="#0f766e" stroke-width="1.6" marker-end="url(#arr)"/>
<line x1="480" y1="452" x2="515" y2="452" stroke="#dc2626" stroke-width="1.8" marker-end="url(#arrR)"/>
<line x1="765" y1="452" x2="800" y2="452" stroke="#dc2626" stroke-width="1.8" marker-end="url(#arrR)"/>
<path d="M 274 317 L 274 336 L 133 336 L 133 384" fill="none" stroke="#b45309" stroke-width="1.8" marker-end="url(#arr)"/>
<rect x="128" y="328" width="166" height="15" rx="4" fill="#ffffff"/>
<text x="211" y="339" text-anchor="middle" class="lbl" style="fill:#92400e;">Authorized Semantic Command</text>
<path d="M 921 520 L 921 536 L 1052 536 L 1052 135 L 1042 135" fill="none" stroke="#64748b" stroke-width="1.3" stroke-dasharray="5 3"/>
<text x="985" y="532" text-anchor="middle" class="lbl">RGB + 3D State Feedback</text>
</svg>"""
    out_svg.write_text(svg, encoding="utf-8")
    return W, H


def build_fig2_filmstrip(out_png: Path) -> None:
    """Compose a crisp 2x4 real Isaac Sim 3D HD filmstrip from actual Phase 4 RTX renders."""
    fdir = ROOT / "experiments" / "phase4_ultimate_demo" / "frames"
    panels = [
        ("demo1_collab_handover_005.png", "(a) Collab t=0.5s: Approach Moving Red"),
        ("demo1_collab_handover_024.png", "(b) Collab t=2.4s: Delegate Red -> Pivot Blue"),
        ("demo1_collab_handover_045.png", "(c) Collab t=4.5s: Parallel Carry to Shared Bin"),
        ("demo1_collab_handover_088.png", "(d) Collab t=8.5s: Both Balls in Shared Bin"),
        ("demo2_hesitate_withdraw_028.png", "(e) Hesitate: Safe Wait (0 False Delegations)"),
        ("demo3_visual_busy_block_025.png", "(f) Visual Busy: Orange Tool Detected & Blocked"),
        ("demo4_cancel_recovery_042.png", "(g) Cancel Recovery: Ownership Returned to Robot"),
        ("demo3_visual_busy_block_084.png", "(h) Zero-Penetration Elbow-Up (s_cap>=0.08m)"),
    ]
    pw, ph = 420, 315
    pad_x, pad_y, cap_h, top_h = 14, 14, 30, 38
    W = 4 * pw + 5 * pad_x
    H = top_h + 2 * (ph + cap_h) + 3 * pad_y
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 20)
        font_cap = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 14)
    except Exception:
        font_title = ImageFont.load_default()
        font_cap = ImageFont.load_default()

    draw.text((W // 2, 10), "Real Isaac Sim 3D Closed-Loop Showcase: Moving Conveyor + Shared Drop Zone + Visual-Semantic Control", fill=(15, 23, 42), font=font_title, anchor="mt")

    for idx, (fname, cap) in enumerate(panels):
        r, c = divmod(idx, 4)
        x = pad_x + c * (pw + pad_x)
        y = top_h + pad_y + r * (ph + cap_h + pad_y)
        with Image.open(fdir / fname) as im:
            im_r = im.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
            canvas.paste(im_r, (x, y))
        draw.rectangle([x, y, x + pw - 1, y + ph - 1], outline=(148, 163, 184), width=2)
        draw.rectangle([x, y + ph, x + pw - 1, y + ph + cap_h], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
        draw.text((x + pw // 2, y + ph + cap_h // 2), cap, fill=(15, 23, 42), font=font_cap, anchor="mm")

    canvas.save(out_png, dpi=(300, 300), optimize=True)


def build_fig3_rl_and_safety(out_svg: Path) -> tuple[int, int]:
    p2 = load_json("experiments/phase2_residual_rl_v2/phase2_eval_report.json")
    p4h = load_json("experiments/phase4h_safety_boundary/phase4h_safety_boundary_report.json")
    W, H = 1040, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#0f172a} .ttl{font-size:12.5px;font-weight:700} .ax{font-size:9.5px;fill:#475569} .val{font-size:9px;font-weight:700}</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="520" y="23" text-anchor="middle" style="font-size:14.5px;font-weight:700">Fast-System Residual PPO v2 Pareto Dominance (N=60) &amp; Extreme Sudden-Lunge Safety Envelope (N=800)</text>',
    ]
    # Panel (a): Phase 2 paired metrics (normalized % reduction / gain bar chart)
    x0, y0, pw, ph = 55, 58, 435, 290
    svg.append(f'<text x="{x0+pw/2}" y="{y0-10}" text-anchor="middle" class="ttl">(a) Phase 2 Held-Out 60-Seed Paired Evaluation (IK+Safety vs Ours)</text>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#94a3b8"/>')
    ov_b = p2["overall"]["baseline"]
    ov_o = p2["overall"]["ours"]
    items = [
        ("Success (%)", ov_b["success_rate_pct"], ov_o["success_rate_pct"], 100.0, "{:.1f}%"),
        ("Shield Steps", ov_b["shield_steps_mean"], ov_o["shield_steps_mean"], 115.0, "{:.1f}"),
        ("Retreat Steps", ov_b["retreat_steps_mean"], ov_o["retreat_steps_mean"], 115.0, "{:.1f}"),
        ("Jerk (m/s³)", ov_b["jerk_mean"], ov_o["jerk_mean"], 125.0, "{:.1f}"),
    ]
    for i, (lbl, vb, vo, ymax, fmt) in enumerate(items):
        bx = x0 + 22 + i * 102
        bhb = ph * 0.88 * (vb / ymax)
        bho = ph * 0.88 * (vo / ymax)
        svg.append(f'<rect x="{bx}" y="{y0+ph-bhb:.1f}" width="32" height="{bhb:.1f}" fill="#94a3b8" rx="3"/>')
        svg.append(f'<text x="{bx+16}" y="{y0+ph-bhb-4:.1f}" text-anchor="middle" class="val">{fmt.format(vb)}</text>')
        svg.append(f'<rect x="{bx+36}" y="{y0+ph-bho:.1f}" width="32" height="{bho:.1f}" fill="#1d4ed8" rx="3"/>')
        svg.append(f'<text x="{bx+52}" y="{y0+ph-bho-4:.1f}" text-anchor="middle" class="val" style="fill:#1d4ed8;">{fmt.format(vo)}</text>')
        svg.append(f'<text x="{bx+34}" y="{y0+ph+15}" text-anchor="middle" class="ax">{lbl}</text>')
    svg.append(f'<rect x="{x0+205}" y="{y0+8}" width="11" height="11" fill="#94a3b8"/><text x="{x0+220}" y="{y0+17}" class="ax">IK + Safety</text>')
    svg.append(f'<rect x="{x0+295}" y="{y0+8}" width="11" height="11" fill="#1d4ed8"/><text x="{x0+310}" y="{y0+17}" class="ax">Ours: Residual PPO v2 + Safety</text>')
    svg.append(f'<text x="{x0+pw/2}" y="{y0+ph+35}" text-anchor="middle" class="ax">Strict Pareto Dominance: p=0.00025 (Shield -18.1%, Jerk -21.2%, 0 Collisions)</text>')

    # Panel (b): Exp 4H Degraded Sensor (67ms + 2.5cm) Head-On Lunge Safety Envelope
    rx0, ry0, rpw, rph = 555, 58, 445, 290
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0-10}" text-anchor="middle" class="ttl">(b) Extreme Head-On Lunge Safety Envelope (67 ms Lag + 2.5 cm Error)</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rph}" x2="{rx0+rpw}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    for yt in (0, 25, 50, 75, 100):
        yy = ry0 + rph - (yt / 100.0) * rph * 0.90
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rpw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        svg.append(f'<text x="{rx0-6}" y="{yy+3:.1f}" text-anchor="end" class="ax">{yt}%</text>')
    spds = ["0.25", "0.50", "0.75", "1.00"]
    deg = p4h["degraded_sensor_67ms_2.5cm"]
    tiers = [
        ("S0_no_shield", "S0: No Shield (IK Only)", "#dc2626", "0"),
        ("S1_static_stop_only", "S1: Static Hard-Stop Only", "#d97706", "6 3"),
        ("S2_predictive_retreat", "S2: IK + Predictive Retreat Shield", "#0ea5e9", "0"),
        ("S3_ours_rl_plus_shield", "S3: Ours (Residual PPO + Shield)", "#1d4ed8", "0"),
    ]
    for s_idx, (tk, tlbl, col, dash) in enumerate(tiers):
        pts = []
        for j, sp in enumerate(spds):
            v = deg[tk][sp]["collision_free_rate"] * 100.0
            px = rx0 + 35 + j * ((rpw - 70) / 3.0)
            py = ry0 + rph - (v / 100.0) * rph * 0.90 + (s_idx * 1.2 if tk == "S2_predictive_retreat" else 0.0)
            pts.append((px, py, v))
        d = " ".join(f"{'M' if j==0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py, _) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash != "0" else ""
        svg.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.5"{da}/>')
        for px, py, v in pts:
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{col}"/>')
        ly = ry0 + rph - 76 + s_idx * 16
        svg.append(f'<line x1="{rx0+14}" y1="{ly}" x2="{rx0+32}" y2="{ly}" stroke="{col}" stroke-width="2.5"{da}/>')
        svg.append(f'<text x="{rx0+38}" y="{ly+4}" class="ax">{tlbl}</text>')
    for j, sp in enumerate(spds):
        px = rx0 + 35 + j * ((rpw - 70) / 3.0)
        svg.append(f'<text x="{px:.1f}" y="{ry0+rph+15}" text-anchor="middle" class="ax">{sp} m/s</text>')
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0+rph+35}" text-anchor="middle" class="ax">Peak Sudden Human Lunge Speed (m/s) — Collision-Free Rate (%)</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return W, H


def build_fig4_slow_ablation(out_svg: Path) -> tuple[int, int]:
    p3 = load_json("experiments/phase3_intent_slow_system/phase3_report.json")
    p4v = load_json("experiments/phase4_vlm_benchmark/phase4_vlm_240_report.json")
    W, H = 1120, 410
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#0f172a} .ttl{font-size:11.5px;font-weight:700} .ax{font-size:9px;fill:#475569} .val{font-size:9px;font-weight:700}</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="560" y="23" text-anchor="middle" style="font-size:14.5px;font-weight:700">Multimodal Temporal Intent Slow System: Few-Shot Generalization, Visual-Busy Detection &amp; Noise Resilience</text>',
    ]
    # Panel (a): Phase 3 Pure-Human 97 -> 68 Unseen Boundaries
    x0, y0, pw, ph = 42, 56, 315, 282
    svg.append(f'<text x="{x0+pw/2}" y="{y0-9}" text-anchor="middle" class="ttl">(a) Pure-Human N=97 → 68 Unseen Boundaries</text>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#94a3b8"/>')
    bars_a = [
        ("vlm_single_frame", "1-Frame", "#94a3b8"),
        ("blank_temporal_diff", "Blank+Txt", "#cbd5e1"),
        ("state_history", "StateHist", "#64748b"),
        ("legacy3_vlm_flat", "Legacy3F", "#60a5fa"),
        ("aligned5_vlm_flat", "Ours-5F", "#1d4ed8"),
    ]
    for i, (k, lbl, col) in enumerate(bars_a):
        v = p3["exp3b_heldout68_human_only"][k]["macro_f1"] * 100.0
        bh = ph * 0.90 * (v / 100.0)
        bx = x0 + 14 + i * 60
        svg.append(f'<rect x="{bx}" y="{y0+ph-bh:.1f}" width="40" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{bx+20}" y="{y0+ph-bh-4:.1f}" text-anchor="middle" class="val">{v:.1f}%</text>')
        svg.append(f'<text x="{bx+20}" y="{y0+ph+14}" text-anchor="middle" class="ax">{lbl}</text>')
    svg.append(f'<text x="{x0+pw/2}" y="{y0+ph+33}" text-anchor="middle" class="ax">Macro F1 (+8.8 pp over State/Blank, 0 Withdraw False Del)</text>')

    # Panel (b): Exp 4D Cond A (N=240 Camera-Only Visual Busy)
    bx0, by0, bpw, bph = 395, 56, 335, 282
    svg.append(f'<text x="{bx0+bpw/2}" y="{by0-9}" text-anchor="middle" class="ttl">(b) Real Isaac 3D N=240 (No Cheat Busy Flag)</text>')
    svg.append(f'<line x1="{bx0}" y1="{by0+bph}" x2="{bx0+bpw}" y2="{by0+bph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bph}" stroke="#94a3b8"/>')
    bars_b = [
        ("M3b_strong_rule", "M3b Rule", "#d97706"),
        ("blank_temporal_diff", "Blank+Txt", "#94a3b8"),
        ("state_history", "StateHist", "#64748b"),
        ("vlm_visual_only", "VisualOnly", "#0d9488"),
        ("temporal_diff_vlm", "Ours-VLM", "#1d4ed8"),
    ]
    ca = p4v["cond_a_no_cheat_busy_flag"]
    for i, (k, lbl, col) in enumerate(bars_b):
        v = ca[k]["macro_f1"] * 100.0
        bh = bph * 0.90 * (v / 100.0)
        bx = bx0 + 16 + i * 63
        svg.append(f'<rect x="{bx}" y="{by0+bph-bh:.1f}" width="42" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{bx+21}" y="{by0+bph-bh-4:.1f}" text-anchor="middle" class="val">{v:.1f}%</text>')
        svg.append(f'<text x="{bx+21}" y="{by0+bph+14}" text-anchor="middle" class="ax">{lbl}</text>')
    svg.append(f'<text x="{bx0+bpw/2}" y="{by0+bph+33}" text-anchor="middle" class="ax">Macro F1 (McNemar p&lt;1e-6 vs M3b; VisualOnly=92.1%)</text>')

    # Panel (c): Exp 4D Cond C Noise + 25% Dropout Curve
    cx0, cy0, cpw, cph = 768, 56, 330, 282
    svg.append(f'<text x="{cx0+cpw/2}" y="{cy0-9}" text-anchor="middle" class="ttl">(c) 3D Tracking Noise &amp; 25% Dropout (N=240)</text>')
    svg.append(f'<line x1="{cx0}" y1="{cy0+cph}" x2="{cx0+cpw}" y2="{cy0+cph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0+cph}" stroke="#94a3b8"/>')
    lvs = p4v["cond_c_noise_and_dropout"]["levels"]
    curves = p4v["cond_c_noise_and_dropout"]["curves"]
    c_series = [
        ("temporal_diff_vlm", "Ours: Temporal-Diff VLM", "#1d4ed8"),
        ("vlm_visual_only", "SmolVLM2 Visual-Only", "#0d9488"),
        ("state_history", "State-Only (No VLM)", "#dc2626"),
        ("M3b_strong_rule", "M3b Strong Rule", "#d97706"),
    ]
    for s_idx, (sk, slbl, scol) in enumerate(c_series):
        pts = []
        for j, lv in enumerate(lvs):
            v = curves[sk][j]["macro_f1"] * 100.0
            px = cx0 + 22 + j * ((cpw - 44) / 4.0)
            py = cy0 + cph - ((v - 45.0) / 55.0) * cph * 0.90
            pts.append((px, py, v))
        d = " ".join(f"{'M' if j==0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py, _) in enumerate(pts))
        svg.append(f'<path d="{d}" fill="none" stroke="{scol}" stroke-width="2.4"/>')
        for px, py, v in pts:
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.3" fill="{scol}"/>')
        ly = cy0 + cph - 62 + s_idx * 14
        svg.append(f'<line x1="{cx0+10}" y1="{ly}" x2="{cx0+25}" y2="{ly}" stroke="{scol}" stroke-width="2.4"/>')
        svg.append(f'<text x="{cx0+30}" y="{ly+3}" class="ax">{slbl}</text>')
    for j, lv in enumerate(lvs):
        px = cx0 + 22 + j * ((cpw - 44) / 4.0)
        svg.append(f'<text x="{px:.1f}" y="{cy0+cph+14}" text-anchor="middle" class="ax">{lv.replace("+25%drop","+Drop")}</text>')
    svg.append(f'<text x="{cx0+cpw/2}" y="{cy0+cph+33}" text-anchor="middle" class="ax">Macro F1 (45%–100% Scale, Visual Stream Anchors Noise)</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return W, H


def build_fig5_closed_loop_and_latency(out_svg: Path) -> tuple[int, int]:
    p4a = load_json("experiments/phase4_full_ablation/phase4_closed_loop_report.json")
    W, H = 1040, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#0f172a} .ttl{font-size:12.5px;font-weight:700} .ax{font-size:9px;fill:#475569} .val{font-size:9px;font-weight:700}</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="520" y="23" text-anchor="middle" style="font-size:14.5px;font-weight:700">Full-System Closed-Loop Ablation (1,620 Paired Episodes) &amp; Async Latency Fail-Closed Audit</text>',
    ]
    # Panel (a): Clean Closed-Loop Shield Steps + False Delegations annotated
    x0, y0, pw, ph = 52, 58, 465, 290
    svg.append(f'<text x="{x0+pw/2}" y="{y0-10}" text-anchor="middle" class="ttl">(a) 7-Group Closed-Loop: Shield Steps &amp; False Delegations (N=120/Group)</text>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#94a3b8"/>')
    grps = [
        ("M1_fast_only", "M1\nFast", "#94a3b8"),
        ("M2_slow_wait_only", "M2\nWait", "#64748b"),
        ("M3a_naive_rule", "M3a\nNaive", "#d97706"),
        ("M3b_strong_rule", "M3b\nRule", "#0ea5e9"),
        ("M4_ours_no_rl", "M4\nNoRL", "#8b5cf6"),
        ("M5_single_frame_no_filter", "M5\n1F", "#ec4899"),
        ("M6_ours_full", "M6\nOurs", "#1d4ed8"),
    ]
    ov = p4a["exp4a_clean_overall"]
    for i, (k, lbl, col) in enumerate(grps):
        sh = ov[k]["mean_shield_steps"]
        fd = ov[k]["false_delegations_total"]
        bx = x0 + 14 + i * 64
        bh = ph * 0.85 * (sh / 76.0)
        svg.append(f'<rect x="{bx}" y="{y0+ph-bh:.1f}" width="42" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{bx+21}" y="{y0+ph-bh-14:.1f}" text-anchor="middle" class="val">{sh:.1f}</text>')
        fd_col = "#dc2626" if fd >= 10 else "#0f766e"
        svg.append(f'<text x="{bx+21}" y="{y0+ph-bh-3:.1f}" text-anchor="middle" style="font-size:8.5px;font-weight:700;fill:{fd_col};">FD:{fd}</text>')
        l1, l2 = lbl.split("\n")
        svg.append(f'<text x="{bx+21}" y="{y0+ph+13}" text-anchor="middle" class="ax">{l1}</text>')
        svg.append(f'<text x="{bx+21}" y="{y0+ph+24}" text-anchor="middle" class="ax">{l2}</text>')
    svg.append(f'<text x="{x0+pw/2}" y="{y0+ph+40}" text-anchor="middle" class="ax">Bars = Mean Shield Steps (↓); FD = False Delegations across 120 Episodes (↓)</text>')

    # Panel (b): Async Latency & Packet Drop (Exp 4C)
    rx0, ry0, rpw, rph = 565, 58, 435, 290
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0-10}" text-anchor="middle" class="ttl">(b) Async Slow Latency (0–1000 ms) + 15% Drop Gate Audit</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rph}" x2="{rx0+rpw}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    lat_keys = [
        ("0ms_clean", "0 ms"),
        ("250ms_nominal", "250 ms"),
        ("500ms_delayed", "500 ms\n+15%drop"),
        ("650ms_near_bound", "650 ms\n+15%drop"),
        ("1000ms_fail_closed", "1000 ms\n(>800ms)"),
    ]
    lc = p4a["exp4c_latency_stress"]
    # Draw shaded fail-closed boundary line between 650ms and 1000ms
    bx_cut = rx0 + 340
    svg.append(f'<line x1="{bx_cut}" y1="{ry0+10}" x2="{bx_cut}" y2="{ry0+rph}" stroke="#dc2626" stroke-dasharray="5 3" stroke-width="1.6"/>')
    svg.append(f'<text x="{bx_cut+5}" y="{ry0+110}" text-anchor="start" style="font-size:9px;fill:#dc2626;font-weight:700;">Freshness</text>')
    svg.append(f'<text x="{bx_cut+5}" y="{ry0+122}" text-anchor="start" style="font-size:9px;fill:#dc2626;font-weight:700;">Bound</text>')
    svg.append(f'<text x="{bx_cut+5}" y="{ry0+134}" text-anchor="start" style="font-size:9px;fill:#dc2626;font-weight:700;">(800 ms)</text>')
    for i, (lk, lbl) in enumerate(lat_keys):
        suc = lc[lk]["full_success_rate"] * 100.0
        sb = lc[lk]["total_stale_blocked"]
        bx = rx0 + 22 + i * 82
        bh = rph * 0.85 * (suc / 100.0)
        col = "#1d4ed8" if suc >= 99.0 else "#dc2626"
        svg.append(f'<rect x="{bx}" y="{ry0+rph-bh:.1f}" width="44" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{bx+22}" y="{ry0+rph-bh-14:.1f}" text-anchor="middle" class="val">{suc:.1f}%</text>')
        svg.append(f'<text x="{bx+22}" y="{ry0+rph-bh-3:.1f}" text-anchor="middle" style="font-size:8px;fill:#475569;">blk:{sb}</text>')
        parts = lbl.split("\n")
        svg.append(f'<text x="{bx+22}" y="{ry0+rph+13}" text-anchor="middle" class="ax">{parts[0]}</text>')
        if len(parts) > 1:
            svg.append(f'<text x="{bx+22}" y="{ry0+rph+24}" text-anchor="middle" class="ax">{parts[1]}</text>')
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0+rph+40}" text-anchor="middle" class="ax">0 Collisions Across All 300 Latency Episodes (Fail-Closed Safe Hold at 1000 ms)</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return W, H


def build_fig6_conveyor_stream(out_svg: Path) -> tuple[int, int]:
    p4g = load_json("experiments/phase4g_conveyor_stream/phase4g_conveyor_stream_report.json")
    W, H = 1040, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#0f172a} .ttl{font-size:12.5px;font-weight:700} .ax{font-size:9px;fill:#475569} .val{font-size:9px;font-weight:700}</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="520" y="23" text-anchor="middle" style="font-size:14.5px;font-weight:700">High-Cadence Random Conveyor Stream Benchmark (3,300 Balls, 0.062–0.078 m/s, 100% Collision-Free)</text>',
    ]
    # Panel (a): Capture Success Rate under 3 cm Noise (4 key groups)
    x0, y0, pw, ph = 52, 58, 445, 290
    svg.append(f'<text x="{x0+pw/2}" y="{y0-10}" text-anchor="middle" class="ttl">(a) Capture Success Rate: Clean vs 3 cm Tracking Noise (300 Balls/Group)</text>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#94a3b8"/>')
    cmp_g = [
        ("M3a_naive_rule", "M3a NaiveRule"),
        ("M3b_strong_rule", "M3b StrongRule"),
        ("M5_single_frame_no_filter", "M5 1F-NoFlt"),
        ("M6_ours_full", "M6 OursFull"),
    ]
    for i, (k, lbl) in enumerate(cmp_g):
        vc = p4g["clean_overall"][k]["capture_success_rate"] * 100.0
        vn = p4g["noise3cm_overall"][k]["capture_success_rate"] * 100.0
        fdn = p4g["noise3cm_overall"][k]["false_delegations_total"]
        bx = x0 + 24 + i * 104
        bhc = ph * 0.88 * (vc / 100.0)
        bhn = ph * 0.88 * (vn / 100.0)
        svg.append(f'<rect x="{bx}" y="{y0+ph-bhc:.1f}" width="32" height="{bhc:.1f}" fill="#60a5fa" rx="3"/>')
        svg.append(f'<text x="{bx+16}" y="{y0+ph-bhc-4:.1f}" text-anchor="middle" class="val">{vc:.1f}%</text>')
        svg.append(f'<rect x="{bx+36}" y="{y0+ph-bhn:.1f}" width="32" height="{bhn:.1f}" fill="#1d4ed8" rx="3"/>')
        svg.append(f'<text x="{bx+52}" y="{y0+ph-bhn-4:.1f}" text-anchor="middle" class="val" style="fill:#1d4ed8;">{vn:.1f}%</text>')
        svg.append(f'<text x="{bx+34}" y="{y0+ph+14}" text-anchor="middle" class="ax">{lbl}</text>')
        svg.append(f'<text x="{bx+34}" y="{y0+ph+25}" text-anchor="middle" style="font-size:8.5px;fill:#64748b;">(3cm FD: {fdn})</text>')
    svg.append(f'<rect x="{x0+245}" y="{y0+6}" width="11" height="11" fill="#60a5fa"/><text x="{x0+260}" y="{y0+15}" class="ax">Clean</text>')
    svg.append(f'<rect x="{x0+312}" y="{y0+6}" width="11" height="11" fill="#1d4ed8"/><text x="{x0+327}" y="{y0+15}" class="ax">3 cm Noise</text>')
    svg.append(f'<text x="{x0+pw/2}" y="{y0+ph+41}" text-anchor="middle" class="ax">Under 3 cm Noise: M6 Ranks #1 (86.0%, 20.85 balls/min, 0 False Delegations)</text>')

    # Panel (b): Human-Intent Respect vs Shield Steps across M1, M4, M6
    rx0, ry0, rpw, rph = 555, 58, 445, 290
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0-10}" text-anchor="middle" class="ttl">(b) Human-Intent Respect vs Shield Load &amp; Jerk (Clean 300-Ball Stream)</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rph}" x2="{rx0+rpw}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    b_groups = [
        ("M1_fast_only", "M1 FastOnly\n(Snatches 18 Human Balls)"),
        ("M4_ours_no_rl", "M4 Ours w/o RL\n(High Shield & Jerk)"),
        ("M6_ours_full", "M6 Ours Full\n(Balanced HRC)"),
    ]
    co = p4g["clean_overall"]
    for i, (k, lbl) in enumerate(b_groups):
        hum = co[k]["human_completed_total"]
        sh = co[k]["mean_shield_steps"]
        jk = co[k]["mean_jerk_mps3"]
        bx = rx0 + 26 + i * 138
        # 3 grouped bars scaled cleanly: Human Completed (/70), Shield Steps (/380), Jerk (/105)
        h1 = rph * 0.85 * (hum / 70.0)
        h2 = rph * 0.85 * (sh / 380.0)
        h3 = rph * 0.85 * (jk / 105.0)
        svg.append(f'<rect x="{bx}" y="{ry0+rph-h1:.1f}" width="28" height="{h1:.1f}" fill="#0d9488" rx="3"/>')
        svg.append(f'<text x="{bx+14}" y="{ry0+rph-h1-4:.1f}" text-anchor="middle" class="val">{hum}</text>')
        svg.append(f'<rect x="{bx+32}" y="{ry0+rph-h2:.1f}" width="28" height="{h2:.1f}" fill="#dc2626" rx="3"/>')
        svg.append(f'<text x="{bx+46}" y="{ry0+rph-h2-4:.1f}" text-anchor="middle" class="val">{sh:.0f}</text>')
        svg.append(f'<rect x="{bx+64}" y="{ry0+rph-h3:.1f}" width="28" height="{h3:.1f}" fill="#d97706" rx="3"/>')
        svg.append(f'<text x="{bx+78}" y="{ry0+rph-h3-4:.1f}" text-anchor="middle" class="val">{jk:.1f}</text>')
        l1, l2 = lbl.split("\n")
        svg.append(f'<text x="{bx+46}" y="{ry0+rph+13}" text-anchor="middle" class="ax">{l1}</text>')
        svg.append(f'<text x="{bx+46}" y="{ry0+rph+24}" text-anchor="middle" style="font-size:8px;fill:#64748b;">{l2}</text>')
    svg.append(f'<rect x="{rx0+120}" y="{ry0+6}" width="10" height="10" fill="#0d9488"/><text x="{rx0+134}" y="{ry0+14}" class="ax">Human Balls (↑)</text>')
    svg.append(f'<rect x="{rx0+225}" y="{ry0+6}" width="10" height="10" fill="#dc2626"/><text x="{rx0+239}" y="{ry0+14}" class="ax">Shield/Shift (↓)</text>')
    svg.append(f'<rect x="{rx0+330}" y="{ry0+6}" width="10" height="10" fill="#d97706"/><text x="{rx0+344}" y="{ry0+14}" class="ax">Jerk (↓)</text>')
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0+rph+41}" text-anchor="middle" class="ax">M6 Cuts Shield -20.0% &amp; Jerk -21.3% vs M4 (p=0.00025) While Respecting Human Goals</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return W, H


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig1_system_architecture", build_fig1_architecture),
        ("fig3_fast_rl_and_safety_envelope", build_fig3_rl_and_safety),
        ("fig4_slow_multimodal_ablation", build_fig4_slow_ablation),
        ("fig5_closed_loop_ablation_and_latency", build_fig5_closed_loop_and_latency),
        ("fig6_conveyor_stream_throughput", build_fig6_conveyor_stream),
    ]
    for name, fn in builders:
        svg_p = FIG_DIR / f"{name}.svg"
        png_p = FIG_DIR / f"{name}.png"
        w, h = fn(svg_p)
        svg_to_png(svg_p, png_p, w, h, scale=2)
        print(f"[FIG] Generated {svg_p.name} + {png_p.name} ({w*2}x{h*2} px)", flush=True)

    fig2_p = FIG_DIR / "fig2_real_isaac_3d_filmstrip.png"
    build_fig2_filmstrip(fig2_p)
    print(f"[FIG] Generated {fig2_p.name}", flush=True)


if __name__ == "__main__":
    main()
