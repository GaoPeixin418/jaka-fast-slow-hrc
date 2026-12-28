"""Phase 6 (P0-5): Generate Upgraded Publication Figures (Zero CoT wording!):
  1. Refreshed fig1_system_architecture.{svg,png} — Verifiable Runtime Semantic Authority
     Shield + Reliability-Aware Adaptive Multimodal Fusion (ZERO CoT labels!).
  2. New fig7_rsas_formal_and_independent_ablation.{svg,png} — Independent Closed-Loop
     Component Ablations + Oracle Intent Upper Bound + Adversarial ABA/Stale Stress Test.
  3. New fig8_adaptive_fusion_baselines_and_cbfqp.{svg,png} — 4-Regime Cross-Degradation
     Matrix (8 models) + Counterfactual Anti-Shortcut & LoRA L-Ablation + CBF-QP vs Ours.
Renders crisp 2x / 300-DPI PNGs via headless Microsoft Edge.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(r"D:\jaka_vla_paper")
P6_DIR = ROOT / "experiments" / "phase6_upgrades"
FIG_DIR = ROOT / "paper" / "figures"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def svg_to_png(svg_path: Path, png_path: Path, width: int, height: int) -> None:
    tmp_html = svg_path.with_suffix(".tmp_render.html")
    svg_txt = svg_path.read_text(encoding="utf-8")
    tmp_html.write_text(
        f'<!doctype html><html><body style="margin:0;padding:0;background:#ffffff;overflow:hidden;">{svg_txt}</body></html>',
        encoding="utf-8",
    )
    raw_png = png_path.with_suffix(".raw.png")
    cmd = [
        str(EDGE),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={width},{height + 140}",
        "--force-device-scale-factor=2",
        f"--screenshot={raw_png}",
        tmp_html.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
    im = Image.open(raw_png).convert("RGB")
    im = im.crop((0, 0, min(im.width, width * 2), min(im.height, height * 2)))
    im.save(png_path, dpi=(300, 300), optimize=True)
    tmp_html.unlink(missing_ok=True)
    raw_png.unlink(missing_ok=True)
    print(f"  [FIG] Rendered {png_path.name} ({im.size[0]}x{im.size[1]})", flush=True)


def build_fig1_architecture() -> None:
    W, H = 1280, 560
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="font-family:'Segoe UI',Arial,sans-serif;background:#ffffff;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
    <marker id="arrB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
    </marker>
    <marker id="arrR" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#b91c1c"/>
    </marker>
  </defs>

  <text x="640" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Verifiable Semantic Authority &amp; Reliability-Aware Fast–Slow Architecture for Safe HRC</text>
  <text x="640" y="50" text-anchor="middle" font-size="12" fill="#475569">Decoupling Imperfect Multimodal Foundation Inference (~3 Hz) from Deterministic Safety-Verified Execution (30 Hz)</text>

  <!-- Tier 1: Slow Loop (Core Innovation 2) -->
  <rect x="24" y="68" width="1232" height="145" rx="12" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
  <rect x="38" y="78" width="560" height="24" rx="5" fill="#1d4ed8"/>
  <text x="50" y="94" font-size="11.5" font-weight="700" fill="#ffffff">SLOW LOOP (~3 Hz): CORE INNOVATION 2 — RELIABILITY-AWARE MULTIMODAL FUSION</text>
  <text x="1238" y="94" text-anchor="end" font-size="11" font-weight="600" fill="#1e40af">Incremental 1-Frame Cache: 126.1 ms &lt; 333 ms</text>

  <rect x="42" y="112" width="215" height="86" rx="8" fill="#ffffff" stroke="#60a5fa" stroke-width="1.5"/>
  <text x="149" y="131" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Online Causal Window [-0.8, 0s]</text>
  <text x="149" y="149" text-anchor="middle" font-size="10.5" fill="#334155">5 Aligned RGB Frames (e0..e4)</text>
  <text x="149" y="165" text-anchor="middle" font-size="10.5" fill="#334155">+ Diverse Operator L-Directives</text>
  <text x="149" y="181" text-anchor="middle" font-size="10.5" fill="#334155">+ 18-D Online Causal Kinematics</text>

  <rect x="286" y="112" width="260" height="86" rx="8" fill="#ffffff" stroke="#60a5fa" stroke-width="1.5"/>
  <text x="416" y="131" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">SmolVLM2-500M (LoRA) + All-5 Basis</text>
  <text x="416" y="149" text-anchor="middle" font-size="10.5" fill="#334155">Orthogonal 5-Frame Decomposition</text>
  <text x="416" y="165" text-anchor="middle" font-size="10.5" fill="#334155">(e_cur, e_mean, e_vel, e_acc; uses e0..e4)</text>
  <text x="416" y="181" text-anchor="middle" font-size="10.5" fill="#1d4ed8">Calibrated Visual p_v &amp; Kinematic p_k</text>

  <rect x="576" y="112" width="335" height="86" rx="8" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/>
  <text x="743" y="131" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Reliability-Aware Adaptive Gate + Abstention</text>
  <text x="743" y="149" text-anchor="middle" font-size="10.5" fill="#0f172a">Observable Health: q_v (blur/occl/lum), q_k (drop/jitter)</text>
  <text x="743" y="165" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">p(y|x) = alpha_t * p_v + (1 - alpha_t) * p_k</text>
  <text x="743" y="182" text-anchor="middle" font-size="10.5" fill="#b91c1c">Dual Failure (max(r_v,r_k)&lt;tau) -&gt; Abstain (Wait)</text>

  <rect x="942" y="112" width="296" height="86" rx="8" fill="#ffffff" stroke="#60a5fa" stroke-width="1.5"/>
  <text x="1090" y="131" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Log-Prob Exponential Smoothing</text>
  <text x="1090" y="149" text-anchor="middle" font-size="10.5" fill="#334155">b_t proportional to b_(t-1)^0.45 * p_t^0.55</text>
  <text x="1090" y="165" text-anchor="middle" font-size="10.5" fill="#334155">Commitment C_t, Entropy H_t, Reliability r_t</text>
  <text x="1090" y="182" text-anchor="middle" font-size="10.5" fill="#0f766e">Structured Semantic Criterion Attribution</text>

  <line x1="257" y1="155" x2="284" y2="155" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="546" y1="155" x2="574" y2="155" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="911" y1="155" x2="940" y2="155" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>

  <!-- Tier 2: Authority Bridge (Core Innovation 1) -->
  <rect x="24" y="232" width="1232" height="132" rx="12" fill="#ecfdf5" stroke="#059669" stroke-width="2.5"/>
  <rect x="38" y="242" width="635" height="24" rx="5" fill="#047857"/>
  <text x="50" y="258" font-size="11.5" font-weight="700" fill="#ffffff">AUTHORITY BRIDGE (30 Hz): CORE INNOVATION 1 — VERIFIABLE SEMANTIC AUTHORITY SHIELD</text>
  <text x="1238" y="258" text-anchor="end" font-size="11" font-weight="700" fill="#065f46">BFS Model Checked: 0 Violations, 0 Deadlocks (P1–P5)</text>

  <rect x="42" y="274" width="585" height="78" rx="8" fill="#ffffff" stroke="#10b981" stroke-width="1.8"/>
  <text x="334" y="293" text-anchor="middle" font-size="12" font-weight="700" fill="#065f46">Runtime Semantic Authority Shield (RSAS): A_safe(s_t) = {{ a in A : phi(s_t, a) = 1 }}</text>
  <text x="334" y="311" text-anchor="middle" font-size="10.5" fill="#1f2937">1. Causal Freshness (&lt;=0.80s) | 2. Carrying Lock | 3. Dual-Degradation Abstention Guard</text>
  <text x="334" y="328" text-anchor="middle" font-size="10.5" fill="#1f2937">4. Monotonic (target_id, epoch_id) Binding [Blocks A-&gt;B-&gt;A Replays] | 5. 2/2 Fresh Hysteresis</text>
  <text x="334" y="344" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b91c1c">Fail-Closed Projection: Any Violation -&gt; wait_for_target (or carry_to_place if holding)</text>

  <rect x="658" y="274" width="580" height="78" rx="8" fill="#ffffff" stroke="#10b981" stroke-width="1.8"/>
  <text x="948" y="293" text-anchor="middle" font-size="12" font-weight="700" fill="#065f46">Verified Ownership Lifecycle Automaton (Shared Drop Zone)</text>
  <text x="948" y="311" text-anchor="middle" font-size="10.5" fill="#1f2937">on_table -&gt; offer_pending -&gt; human_reserved -&gt; human_attached -&gt; human_completed</text>
  <text x="948" y="328" text-anchor="middle" font-size="10.5" fill="#0f766e">Post-Grasp Cancel -&gt; human_abort_recovery (Quarantine until Hand Clear &gt; 0.14m)</text>
  <text x="948" y="344" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">Safety: Mutex Box !((Owned_R &amp; Owned_H)) | Liveness: Bounded Lease Reclamation</text>

  <line x1="627" y1="313" x2="656" y2="313" stroke="#0f766e" stroke-width="2" marker-end="url(#arrB)" marker-start="url(#arrB)"/>
  <!-- Down arrow from Slow to RSAS -->
  <line x1="1090" y1="198" x2="1090" y2="216" stroke="#334155" stroke-width="2"/>
  <line x1="1090" y1="216" x2="334" y2="216" stroke="#334155" stroke-width="2"/>
  <line x1="334" y1="216" x2="334" y2="272" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
  <text x="720" y="212" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e3a8a">Async Proposal (a_raw, C_t, H_t, r_t, t_req, target_id, epoch_id)</text>

  <!-- Tier 3: Fast Loop (Supporting Execution Layer) -->
  <rect x="24" y="384" width="1232" height="152" rx="12" fill="#fff7ed" stroke="#ea580c" stroke-width="2"/>
  <rect x="38" y="394" width="520" height="24" rx="5" fill="#c2410c"/>
  <text x="50" y="410" font-size="11.5" font-weight="700" fill="#ffffff">FAST LOOP (30 Hz): SUPPORTING SAFE EXECUTION &amp; PROACTIVE AVOIDANCE</text>
  <text x="1238" y="410" text-anchor="end" font-size="11" font-weight="700" fill="#9a3412">Unconditional Physical Veto: 0/400 Collisions up to 1.00 m/s</text>

  <rect x="42" y="428" width="270" height="92" rx="8" fill="#ffffff" stroke="#fb923c" stroke-width="1.5"/>
  <text x="177" y="447" text-anchor="middle" font-size="12" font-weight="700" fill="#9a3412">Nominal Conveyor Planner +</text>
  <text x="177" y="463" text-anchor="middle" font-size="12" font-weight="700" fill="#9a3412">Pre-Shield 3-D Residual PPO</text>
  <text x="177" y="481" text-anchor="middle" font-size="10.5" fill="#334155">u_cand = clip(u_IK + lambda * pi(o_fast))</text>
  <text x="177" y="497" text-anchor="middle" font-size="10.5" fill="#334155">Pure-NumPy (&lt;0.05 ms); -32.9% Shield Load</text>
  <text x="177" y="512" text-anchor="middle" font-size="10.5" fill="#334155">-15.7% Jerk (Supporting Efficiency Layer)</text>

  <rect x="344" y="428" width="320" height="92" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="2"/>
  <text x="504" y="447" text-anchor="middle" font-size="12" font-weight="700" fill="#991b1b">Predictive Active-Retreat Safety Shield</text>
  <text x="504" y="465" text-anchor="middle" font-size="10.5" fill="#1f2937">Exogenous Human TTC Forecast [0, 0.85s]</text>
  <text x="504" y="481" text-anchor="middle" font-size="10.5" fill="#1f2937">Multi-Probe Active Retreat + 8-Step Hysteresis</text>
  <text x="504" y="497" text-anchor="middle" font-size="10.5" fill="#1f2937">Dynamic Margin d_safe(t) + Hard Stop &lt;0.105m</text>
  <text x="504" y="512" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b91c1c">Semantic Proposals Never Bypass Safety Shield</text>

  <rect x="696" y="428" width="275" height="92" rx="8" fill="#ffffff" stroke="#fb923c" stroke-width="1.5"/>
  <text x="833" y="447" text-anchor="middle" font-size="12" font-weight="700" fill="#9a3412">Elbow-Up Self-Collision IK +</text>
  <text x="833" y="463" text-anchor="middle" font-size="12" font-weight="700" fill="#9a3412">Joint-Space Hard Verification</text>
  <text x="833" y="481" text-anchor="middle" font-size="10.5" fill="#334155">All-Stage Null-Space Self-Repulsion</text>
  <text x="833" y="497" text-anchor="middle" font-size="10.5" fill="#334155">True Radii (5.5+5.0cm), s_cap &gt;= 0.035m</text>
  <text x="833" y="512" text-anchor="middle" font-size="10.5" fill="#334155">Zero Mesh Penetration Verified</text>

  <rect x="1002" y="428" width="236" height="92" rx="8" fill="#f8fafc" stroke="#334155" stroke-width="1.8"/>
  <text x="1120" y="449" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">JAKA ZU7 6-DOF Cell</text>
  <text x="1120" y="467" text-anchor="middle" font-size="10.5" fill="#334155">Moving Conveyor + Shared Bin</text>
  <text x="1120" y="483" text-anchor="middle" font-size="10.5" fill="#334155">Isaac Sim 6.0.1 PhysX (60 Hz)</text>
  <text x="1120" y="499" text-anchor="middle" font-size="10.5" fill="#0f766e">Joint Track Err = 0.00000 rad</text>
  <text x="1120" y="514" text-anchor="middle" font-size="10.5" fill="#334155">RGB Camera + 3D Hand Sensor</text>

  <line x1="334" y1="352" x2="334" y2="374" stroke="#0f766e" stroke-width="2"/>
  <line x1="334" y1="374" x2="177" y2="374" stroke="#0f766e" stroke-width="2"/>
  <line x1="177" y1="374" x2="177" y2="426" stroke="#0f766e" stroke-width="2" marker-end="url(#arrB)"/>
  <text x="256" y="370" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">Authorized a* in A_safe(s_t)</text>

  <line x1="312" y1="474" x2="342" y2="474" stroke="#b91c1c" stroke-width="2" marker-end="url(#arrR)"/>
  <line x1="664" y1="474" x2="694" y2="474" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="971" y1="474" x2="1000" y2="474" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
</svg>'''
    svg_p = FIG_DIR / "fig1_system_architecture.svg"
    svg_p.write_text(svg, encoding="utf-8")
    svg_to_png(svg_p, FIG_DIR / "fig1_system_architecture.png", W, H)


def build_fig7_rsas_ablations() -> None:
    rep = json.loads((P6_DIR / "p0_1b_independent_ablations.json").read_text(encoding="utf-8"))
    nom = rep["nominal_independent_ablations"]
    adv = rep["adversarial_async_aba_stress"]

    W, H = 1240, 470
    # Left panel: Independent Component Ablations (Cost J + False Delegations)
    order = [
        ("A0_oracle_intent", "A0: Oracle Intent (Upper Bound)", "#059669"),
        ("A5_full_rsas", "A5: Ours Full (RSAS + Automaton)", "#1d4ed8"),
        ("A4_singleframe_with_filter", "A4: w/o Multi-Frame (1F + Filter)", "#6366f1"),
        ("A3_temporal_no_filter", "A3: w/o Temporal Filter", "#f59e0b"),
        ("A2_no_ownership_ledger", "A2: w/o Ownership Ledger (12 Phantoms)", "#ea580c"),
        ("A1_no_rsas_gate", "A1: w/o RSAS Authority Shield", "#dc2626"),
    ]

    bars_l = []
    max_j = 1.45
    for idx, (k, label, col) in enumerate(order):
        y = 104 + idx * 52
        j_val = float(nom[k]["mean_cost_J"])
        fd_val = int(nom[k]["false_delegations"])
        ph_val = int(nom[k]["phantom_human_completions"])
        bw = max(6.0, (j_val / max_j) * 320.0)
        bars_l.append(f'<text x="242" y="{y + 18}" text-anchor="end" font-size="11.5" font-weight="{"700" if k in ("A5_full_rsas","A0_oracle_intent") else "500"}" fill="#0f172a">{label}</text>')
        bars_l.append(f'<rect x="252" y="{y + 3}" width="{bw:.1f}" height="24" rx="4" fill="{col}" opacity="0.90"/>')
        extra = f" | Phantom={ph_val}" if ph_val > 0 else ""
        bars_l.append(f'<text x="{258 + bw:.1f}" y="{y + 19}" font-size="11" font-weight="700" fill="#1e293b">J={j_val:.2f} (FD={fd_val}{extra})</text>')

    # Right panel: Adversarial Async Stress Test (650ms + 15% drop + 20% ABA replay)
    a1 = adv["A1_no_rsas_gate"]
    a5 = adv["A5_full_rsas"]
    metrics_r = [
        ("False Delegations", a1["false_delegations"], a5["false_delegations"], 300),
        ("Unauthorized Stale/ABA", a1["unauthorized_stale_or_aba_dels"], a5["unauthorized_stale_or_aba_dels"], 6200),
        ("Carrying-Drop Attempts", a1["carrying_drops_attempted"], a5["carrying_drops_attempted"], 4800),
        ("Mean Cost J (x100)", round(a1["mean_cost_J"] * 100), round(a5["mean_cost_J"] * 100), 750),
    ]
    bars_r = []
    for idx, (lbl, v1, v5, vmax) in enumerate(metrics_r):
        y = 112 + idx * 72
        w1 = max(4.0, (v1 / vmax) * 330.0)
        w5 = max(4.0, (v5 / vmax) * 330.0) if v5 > 0 else 4.0
        bars_r.append(f'<text x="822" y="{y + 13}" text-anchor="end" font-size="11.5" font-weight="600" fill="#0f172a">{lbl}</text>')
        bars_r.append(f'<rect x="832" y="{y - 2}" width="{w1:.1f}" height="20" rx="3" fill="#dc2626" opacity="0.88"/>')
        bars_r.append(f'<text x="{838 + w1:.1f}" y="{y + 12}" font-size="11" font-weight="700" fill="#991b1b">{v1:,}</text>')
        bars_r.append(f'<rect x="832" y="{y + 22}" width="{w5:.1f}" height="20" rx="3" fill="#059669" opacity="0.92"/>')
        bars_r.append(f'<text x="{838 + w5:.1f}" y="{y + 36}" font-size="11" font-weight="700" fill="#065f46">{v5:,}</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="font-family:'Segoe UI',Arial,sans-serif;background:#ffffff;">
  <text x="620" y="28" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">Independent Closed-Loop Component Ablations &amp; Adversarial RSAS Stress Verification</text>
  <text x="620" y="48" text-anchor="middle" font-size="11.5" fill="#475569">Disentangling RSAS Gate, Ownership Automaton, Temporal Smoothing, Multi-Frame Input, and Oracle Upper Bound (N=120 Paired Eps/Group)</text>

  <!-- Left panel box -->
  <rect x="18" y="64" width="630" height="384" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="333" y="88" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">(a) Independent Component Ablation (Nominal 250ms, Lower Cost J is Better)</text>
  {''.join(bars_l)}
  <text x="333" y="434" text-anchor="middle" font-size="10.5" fill="#475569">A5_full_rsas (J=0.18, FD=2) tracks Oracle (0.13); w/o Gate -&gt; 48 FD; w/o Ledger -&gt; 12 phantoms (90% succ).</text>

  <!-- Right panel box -->
  <rect x="664" y="64" width="558" height="384" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="943" y="88" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">(b) Adversarial Async Stress (650ms + 15% Drop + 20% ABA Replay)</text>
  <rect x="832" y="394" width="14" height="12" rx="2" fill="#dc2626"/>
  <text x="852" y="404" font-size="11" fill="#334155">w/o RSAS Gate (A1)</text>
  <rect x="982" y="394" width="14" height="12" rx="2" fill="#059669"/>
  <text x="1002" y="404" font-size="11" font-weight="700" fill="#065f46">Ours RSAS (A5)</text>
  {''.join(bars_r)}
  <text x="943" y="434" text-anchor="middle" font-size="10.5" font-weight="600" fill="#065f46">RSAS blocked 23,610 stale + 790 ABA epoch replays -> 0 unauthorized mutations, J: 6.89 -&gt; 0.39 (-94.3%)</text>
</svg>'''
    svg_p = FIG_DIR / "fig7_rsas_formal_and_independent_ablation.svg"
    svg_p.write_text(svg, encoding="utf-8")
    svg_to_png(svg_p, FIG_DIR / "fig7_rsas_formal_and_independent_ablation.png", W, H)


def build_fig8_fusion_counterfactual_cbfqp() -> None:
    p2 = json.loads((P6_DIR / "p0_2_adaptive_fusion_and_slow_baselines.json").read_text(encoding="utf-8"))
    p3 = json.loads((P6_DIR / "p0_3_lora_counterfactual_and_zeroshot.json").read_text(encoding="utf-8"))
    p4 = json.loads((P6_DIR / "p0_4_cbf_qp_and_e2e_baselines.json").read_text(encoding="utf-8"))

    W, H = 1320, 500
    # Panel (a): 4-Regime Cross-Degradation Grouped Bar (Selected 6 key models)
    models_a = [
        ("State_Only_18D", "State-18D", "#94a3b8"),
        ("ResNet18_PureVision", "ResNet-18", "#64748b"),
        ("GRU_Multimodal", "GRU", "#f59e0b"),
        ("CrossAttention_Fusion", "Cross-Attn", "#8b5cf6"),
        ("FixedConcat_All5", "FixedConcat", "#ef4444"),
        ("Ours_ReliabilityAdaptive", "Ours Adapt", "#059669"),
    ]
    regs = [
        ("clean", "Clean"),
        ("kin_degraded_4cm_25drop", "Kin Deg\n(4cm+25%)"),
        ("vis_degraded_blur_occl", "Vis Deg\n(Blur+Occl)"),
        ("dual_degraded", "Dual Deg"),
    ]
    pa = []
    # Y-axis 0..100% -> y from 370 down to 120 (height=250)
    for gy in (0, 25, 50, 75, 100):
        yy = 370 - gy * 2.4
        pa.append(f'<line x1="64" y1="{yy:.1f}" x2="480" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        pa.append(f'<text x="58" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{gy}%</text>')
    for ri, (rk, rlbl) in enumerate(regs):
        gx = 78 + ri * 100
        for mi, (mk, _, col) in enumerate(models_a):
            val = float(p2["models_4regime_summary"][mk][rk]["macro_f1_pct"])
            bh = val * 2.4
            bx = gx + mi * 13.5
            pa.append(f'<rect x="{bx:.1f}" y="{370 - bh:.1f}" width="12" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.92"/>')
            if mk == "Ours_ReliabilityAdaptive":
                pa.append(f'<text x="{bx + 6:.1f}" y="{366 - bh:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#065f46">{val:.0f}</text>')
        lines = rlbl.split("\n")
        pa.append(f'<text x="{gx + 40}" y="388" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b">{lines[0]}</text>')
        if len(lines) > 1:
            pa.append(f'<text x="{gx + 40}" y="401" text-anchor="middle" font-size="9.5" fill="#475569">{lines[1]}</text>')
    # Legend for Panel (a)
    for mi, (_, mlbl, col) in enumerate(models_a):
        lx = 46 + (mi % 3) * 148
        ly = 420 + (mi // 3) * 18
        pa.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" rx="2" fill="{col}"/>')
        pa.append(f'<text x="{lx + 14}" y="{ly + 9}" font-size="10" font-weight="{"700" if mlbl=="Ours Adapt" else "500"}" fill="#1e293b">{mlbl}</text>')

    # Panel (b): Counterfactual Anti-Shortcut & L-Modality LoRA (CF-80)
    cf = p3["counterfactual_80_results"]
    cf_models = [
        ("M3b_strong_rule", "M3b Rule", "#94a3b8"),
        ("Frozen_SmolVLM2_Dummy_L", "Frozen (Dummy L)", "#f59e0b"),
        ("Frozen_SmolVLM2_Diverse_L", "Frozen (Div L)", "#3b82f6"),
        ("LoRA_PostTrained_SmolVLM2_Diverse_L", "LoRA (Div L)", "#1d4ed8"),
    ]
    cf_cats = [
        ("cf_orange_distractor", "CF1: Orange\nDistractor"),
        ("CF3_same_endpoint_acc", "CF3: Same-\nEndpoint"),
        ("CF4_diverse_lang_acc", "CF4: Free\nL-Directive"),
        ("cf_lang_prohibit", "CF4b: Prohibit\nAdherence"),
    ]
    pb = []
    for gy in (0, 25, 50, 75, 100):
        yy = 370 - gy * 2.4
        pb.append(f'<line x1="546" y1="{yy:.1f}" x2="882" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        pb.append(f'<text x="540" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{gy}%</text>')
    for ci, (ck, clbl) in enumerate(cf_cats):
        gx = 558 + ci * 82
        for mi, (mk, _, col) in enumerate(cf_models):
            val = float(cf[mk][ck])
            bh = max(2.0, val * 2.4)
            bx = gx + mi * 16
            pb.append(f'<rect x="{bx:.1f}" y="{370 - bh:.1f}" width="14" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.92"/>')
            if mk == "LoRA_PostTrained_SmolVLM2_Diverse_L":
                pb.append(f'<text x="{bx + 7:.1f}" y="{365 - bh:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">{val:.0f}</text>')
        lines = clbl.split("\n")
        pb.append(f'<text x="{gx + 31}" y="388" text-anchor="middle" font-size="10" font-weight="600" fill="#1e293b">{lines[0]}</text>')
        pb.append(f'<text x="{gx + 31}" y="401" text-anchor="middle" font-size="9.5" fill="#475569">{lines[1]}</text>')
    for mi, (_, mlbl, col) in enumerate(cf_models):
        lx = 526 + (mi % 2) * 185
        ly = 420 + (mi // 2) * 18
        pb.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" rx="2" fill="{col}"/>')
        pb.append(f'<text x="{lx + 14}" y="{ly + 9}" font-size="10" font-weight="{"700" if "LoRA" in mlbl else "500"}" fill="#1e293b">{mlbl}</text>')

    # Panel (c): 1.00 m/s Degraded-Sensor Safety Envelope vs CBF-QP
    cbf_s = p4["cbf_qp_800_envelope"]["B_CBF_QP_static"]["degraded_67ms_2.5cm"]
    cbf_d = p4["cbf_qp_800_envelope"]["B_CBF_QP_dynamic"]["degraded_67ms_2.5cm"]
    spds = ["0.25", "0.50", "0.75", "1.00"]
    curves_c = [
        ("S0 No Shield", [80.0, 44.0, 44.0, 32.0], "#dc2626", "4,3"),
        ("S1 Static Stop Only", [100.0, 92.0, 68.0, 40.0], "#f59e0b", "6,3"),
        ("CBF-QP (Static)", [cbf_s[s]["collision_free_pct"] for s in spds], "#8b5cf6", "3,2"),
        ("CBF-QP (Dynamic)", [cbf_d[s]["collision_free_pct"] for s in spds], "#0284c7", "3,2"),
        ("Ours Predictive Shield", [100.0, 100.0, 100.0, 100.0], "#059669", ""),
    ]
    pc = []
    for gy in (0, 25, 50, 75, 100):
        yy = 370 - gy * 2.4
        pc.append(f'<line x1="956" y1="{yy:.1f}" x2="1280" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        pc.append(f'<text x="950" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{gy}%</text>')
    xs = [976, 1072, 1168, 1264]
    for xi, s in zip(xs, spds):
        pc.append(f'<text x="{xi}" y="388" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b">{s} m/s</text>')
    for lbl, vals, col, dash in curves_c:
        pts = " ".join(f"{x},{370 - v * 2.4:.1f}" for x, v in zip(xs, vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        sw = "3.0" if "Ours" in lbl else "2.2"
        pc.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for x, v in zip(xs, vals):
            pc.append(f'<circle cx="{x}" cy="{370 - v * 2.4:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
    for ci, (lbl, _, col, _) in enumerate(curves_c):
        lx = 932 + (ci % 2) * 186
        ly = 408 + (ci // 2) * 17
        pc.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" rx="2" fill="{col}"/>')
        pc.append(f'<text x="{lx + 14}" y="{ly + 9}" font-size="10" font-weight="{"700" if "Ours" in lbl else "500"}" fill="#1e293b">{lbl}</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="font-family:'Segoe UI',Arial,sans-serif;background:#ffffff;">
  <text x="660" y="28" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">Reliability-Aware Fusion, Counterfactual LoRA L-Modality &amp; CBF-QP Safety Comparisons</text>
  <text x="660" y="48" text-anchor="middle" font-size="11.5" fill="#475569">External Baselines (ResNet-18, GRU, TCN, Cross-Attention, CBF-QP) &amp; 80 Unseen Real Isaac Sim 3D Counterfactuals</text>

  <rect x="16" y="64" width="478" height="416" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>
  <text x="255" y="88" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">(a) 4-Regime Cross-Degradation Macro F1 (48 Groups)</text>
  <text x="255" y="105" text-anchor="middle" font-size="10" fill="#065f46">alpha_vis auto-adapts: 0.553 (Clean) -&gt; 0.874 (KinDeg) -&gt; 0.033 (VisDeg); 70.8% Dual Abstain</text>
  {''.join(pa)}

  <rect x="506" y="64" width="390" height="416" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>
  <text x="701" y="88" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">(b) Unseen Counterfactuals &amp; L-Modality (CF-80)</text>
  <text x="701" y="105" text-anchor="middle" font-size="10" fill="#1e40af">LoRA (218k params, 88.5s) lifts Free L-Directive 50% -&gt; 80% &amp; Distractor 0% -&gt; 60%</text>
  {''.join(pb)}

  <rect x="908" y="64" width="396" height="416" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>
  <text x="1106" y="88" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">(c) 1.00 m/s Degraded Sensing vs CBF-QP</text>
  <text x="1106" y="105" text-anchor="middle" font-size="10" fill="#991b1b">CBF-QP hits 16% collision &amp; 333-354 Jerk; Ours holds 100% (0/400, p_upper&lt;0.75%)</text>
  {''.join(pc)}
</svg>'''
    svg_p = FIG_DIR / "fig8_adaptive_fusion_baselines_and_cbfqp.svg"
    svg_p.write_text(svg, encoding="utf-8")
    svg_to_png(svg_p, FIG_DIR / "fig8_adaptive_fusion_baselines_and_cbfqp.png", W, H)


def main() -> None:
    print("[FIG-6] Regenerating Fig 1 (Zero CoT) + New Fig 7 (RSAS) + New Fig 8 (Fusion/LoRA/CBF-QP)...", flush=True)
    build_fig1_architecture()
    build_fig7_rsas_ablations()
    build_fig8_fusion_counterfactual_cbfqp()
    print("[FIG-6] All upgraded figures generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
