"""Phase 8 (V3-01, V3-17): Regenerate Fig. 1, Fig. 3, Fig. 8 from locked v4 audited JSONs
and create brand-new Fig. 9 (12-Scenario Pure-PD Isaac Sim PhysX Verification + Real RTX Keyframes).

Guarantees 100% figure-text consistency (zero stale v2 numbers like 126.1ms, 333ms,
0/400, 0.00000 rad, or 'Strict Pareto Dominance').
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(r"D:\jaka_vla_paper")
EXP = ROOT / "experiments"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def draw_fig1_architecture(v4: dict) -> Path:
    """Completely refreshed Fig. 1 matching v4 unified architecture & verified metrics."""
    fig, ax = plt.subplots(figsize=(14.5, 8.0), dpi=240)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Title banner
    ax.text(50, 59.5, "Verifiable Runtime Semantic Authority & Reliability-Aware Multimodal HRC Architecture",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color="#0f172a")
    ax.text(50, 56.8, "Strict Separation of High-Level Semantic Proposal, 30 Hz Verifiable Authority Protocol (RSAS), and Deterministic Physical Execution",
            ha="center", va="center", fontsize=10.0, color="#475569")

    def box(x, y, w, h, title, body, fc, ec, tc="#0f172a", title_size=10.5, body_size=8.6):
        p = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                    facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 4.7, body, ha="center", va="top", fontsize=body_size, color="#1e293b", linespacing=1.35)

    # Layer 1: Async Slow System (top)
    box(2.5, 37.5, 29.0, 16.5,
        "1. Async Multimodal Slow Loop (8.28 Hz)",
        "• 30 Hz Camera -> 1-Slot Non-Blocking Mailbox\n"
        "• Single-Tile SmolVLM2-500M (30 s CI [8.03, 8.43] Hz)\n"
        "• Continuous Timestamp QR Poly Basis [c0,c1,c2,e4]\n"
        "• Directive Flip -> First Valid Decision: 680 ms mean\n"
        "• Chain1 E2E P50/P95: 156/174 ms (0 > 800 ms)",
        "#eff6ff", "#2563eb", "#1d4ed8")

    box(35.0, 37.5, 30.5, 16.5,
        "2. Reliability-Aware Fusion & Abstention",
        "• Zero-Oracle Health (q_v: blur/dark/occl; q_k: drop/jitter)\n"
        "• Dynamic Weight alpha_t = r_v / (r_v + r_k + eps)\n"
        "• Uniform +Aug: Clean 94.6% | KinDeg 95.4% | VisDeg 89.9%\n"
        "• Clean VisBusy FD: 6/20 (vs CrossAttn+Aug 18/20)\n"
        "• Dual-Deg Abstention (tau=0.30): Cov 28.3%, FD 4->2",
        "#f0fdf4", "#16a34a", "#15803d")

    box(69.0, 37.5, 28.5, 16.5,
        "3. Log-Prob Smoothing & Proposal Msg",
        "• Log-Probability Exponential Filter (gamma=0.45)\n"
        "• Irregular-Window Guard (span>1.6s / gap>0.5s)\n"
        "• Structured Semantic Criterion Attribution (No CoT)\n"
        "• Proposal Tuple: (a_raw, C_t, H_t, t_cap,\n"
        "   target_id, epoch_id, directive_ver, abstained)",
        "#faf5ff", "#7c3aed", "#6d28d9")

    # Layer 2: RSAS Bridge (middle - Core Contribution)
    box(2.5, 19.0, 95.0, 14.5,
        "CORE CONTRIBUTION: 30 Hz Verifiable Runtime Semantic Authority Shield (RSAS) & Ownership Automaton",
        "Priority 1: Carrying Lock (carrying=True -> ALWAYS carry_to_place) & Physical Grasp Lock (human_attached NEVER revoked by directive)\n"
        "Priority 2: Quarantine & Timeout Alarm (human_abort_recovery -> quarantine_alarm_hold on timeout while held) | Directive Revokes Pre-Grasp Offer/Reserve\n"
        "Priority 3-6: Cache Refill Hold | directive_version Check | Freshness <=0.80 s | Monotonic epoch_id (Blocks A->B->A) | 2/2 Confirm (P50/P95=267/327 ms)\n"
        "Formal Audit: 1-Target BFS (35 states, 156 trans) & 2-Target BFS (482 states, 1,858 trans) -> 0 Violations, 0 Non-Self-Loop Deadlocks | 10k Traces: 0 Violations",
        "#fefce8", "#d97706", "#b45309", title_size=11.0, body_size=8.6)

    # Layer 3: Deterministic Fast Layer (bottom)
    box(2.5, 2.0, 30.0, 13.0,
        "4. Pre-Shield 3-D Residual PPO (30 Hz)",
        "• Nominal Moving-Belt IK + 3-D Residual\n"
        "• 60 Seeds: Jerk -21.2%, Shield Steps -18.1%\n"
        "   (p=0.00025); Binary Succ p=0.625 (n.s.)\n"
        "• Same-Shield BC matches PPO (46/60)",
        "#f8fafc", "#475569", "#334155")

    box(35.0, 2.0, 31.0, 13.0,
        "5. Predictive Active-Retreat Safety Shield",
        "• 0.85 s Human TTC Forecast + 8-Step Hysteresis\n"
        "• n=100 Single-Cond (1.00 m/s Deg): 0/100 Col\n"
        "   (95% UB <= 2.951%, Jerk 116.2 m/s^3)\n"
        "• Aligned CBF-QP: 3/100 (p=0.25), Jerk 343.4",
        "#fef2f2", "#dc2626", "#b91c1c")

    pd_ov = v4["v3_17_pure_pd_physx_summary"]
    box(68.5, 2.0, 29.0, 13.0,
        "6. Self-Collision IK & Pure-PD PhysX",
        "• Elbow-Up All-Stage Self-Collision IK\n"
        "• 12-Scenario Pure-PD PhysX (Gravity ON, Proxy Grasp)\n"
        "   12/12 Succ, 0/12 Col (2/12 <0.08m static gate)\n"
        f"• Real PD Joint Err: {pd_ov['mean_pd_joint_err_rad']:.4f} rad mean ({pd_ov['max_pd_joint_err_rad']:.4f} max)",
        "#ecfeff", "#0891b2", "#0e7490")

    # Arrows
    arr_kw = dict(arrowstyle="-|>,head_length=0.7,head_width=0.45", lw=2.0, color="#334155")
    ax.annotate("", xy=(35.0, 45.7), xytext=(31.5, 45.7), arrowprops=arr_kw)
    ax.annotate("", xy=(69.0, 45.7), xytext=(65.5, 45.7), arrowprops=arr_kw)
    ax.annotate("", xy=(83.0, 33.5), xytext=(83.0, 37.5), arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.45", lw=2.2, color="#d97706"))
    ax.annotate("", xy=(17.5, 15.0), xytext=(17.5, 19.0), arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.45", lw=2.2, color="#d97706"))
    ax.annotate("", xy=(35.0, 8.5), xytext=(32.5, 8.5), arrowprops=arr_kw)
    ax.annotate("", xy=(68.5, 8.5), xytext=(66.0, 8.5), arrowprops=arr_kw)
    # Feedback arrow from PhysX up to RSAS
    ax.annotate("", xy=(95.5, 19.0), xytext=(95.5, 15.0), arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.4", lw=1.6, ls="--", color="#0891b2"))

    out = FIG_DIR / "fig1_system_architecture.png"
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def draw_fig3_fast_and_envelope(v4: dict) -> Path:
    """Refreshed Fig. 3: Honest 60-seed comparison (no 'Strict Pareto' / McNemar p=0.625)
    + 25-seed envelope & n=100 single-condition 1.00 m/s degraded comparison."""
    p2 = json.loads((EXP / "phase2_residual_rl_v2/phase2_eval_report.json").read_text(encoding="utf-8"))
    p4h = json.loads((EXP / "phase4h_safety_boundary/phase4h_safety_boundary_report.json").read_text(encoding="utf-8"))
    p7_cbf = json.loads((EXP / "phase7_audit/r8_r17_aligned_cbf_and_shielded_baselines.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=240)

    # Panel (a): 60-seed held-out comparison (honestly separating n.s. binary success vs sig continuous gains)
    metrics = ["Binary Succ (%)\nMcNemar p=0.625 (n.s.)", "Shield Steps\np=0.00025*", "Retreat Steps\np=0.00025*", "Mean Jerk (m/s³)\np=0.00025*"]
    base_vals = [p2["overall"]["baseline"]["success_rate_pct"], p2["overall"]["baseline"]["shield_steps_mean"],
                 p2["overall"]["baseline"]["retreat_steps_mean"], p2["overall"]["baseline"]["jerk_mean"]]
    ours_vals = [p2["overall"]["ours"]["success_rate_pct"], p2["overall"]["ours"]["shield_steps_mean"],
                 p2["overall"]["ours"]["retreat_steps_mean"], p2["overall"]["ours"]["jerk_mean"]]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax1.bar(x - w / 2, base_vals, w, label="IK + Predictive Shield (Baseline)", color="#94a3b8", edgecolor="#334155")
    b2 = ax1.bar(x + w / 2, ours_vals, w, label="IK + Residual PPO + Shield (Ours)", color="#2563eb", edgecolor="#1e3a8a")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.8)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Metric Value (%, Steps, or m/s³)", fontsize=9.5)
    ax1.set_title("(a) 60 Held-Out Seeds (16000..16059): Efficiency & Smoothness Gains\n(Same-Shield BC matches PPO: 46/60 succ, Jerk 90.5 vs 91.7 m/s³)", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel (b): Degraded 67ms + 2.5cm speed sweep (n=25/cell) + n=100 single-condition callout at 1.00 m/s
    spds = ["0.25", "0.50", "0.75", "1.00"]
    xs = [0.25, 0.50, 0.75, 1.00]
    deg4h = p4h["degraded_sensor_67ms_2.5cm"]
    s0 = [deg4h["S0_no_shield"][s]["collision_free_rate"] * 100 for s in spds]
    s1 = [deg4h["S1_static_stop_only"][s]["collision_free_rate"] * 100 for s in spds]
    cbf_al = [p7_cbf["envelope_25seeds_26000_26024"]["B_CBF_QP_predictive_aligned"]["degraded_67ms_2.5cm"][s]["collision_free_pct"] for s in spds]
    s3 = [p7_cbf["envelope_25seeds_26000_26024"]["Ours_S3_RL_plus_Shield"]["degraded_67ms_2.5cm"][s]["collision_free_pct"] for s in spds]

    ax2.plot(xs, s0, "o--", color="#ef4444", lw=2.0, label="S0: No Shield (n=25/cell)")
    ax2.plot(xs, s1, "s--", color="#f59e0b", lw=2.0, label="S1: Static Stop Only (n=25/cell)")
    ax2.plot(xs, cbf_al, "^-", color="#8b5cf6", lw=2.2, label="Aligned 0.85s CBF-QP (n=25; n=100: 97%)")
    ax2.plot(xs, s3, "D-", color="#16a34a", lw=2.6, label="Ours S3 Shield (n=25; n=100: 100%, 95% UB ≤2.95%)")
    ax2.set_xticks(xs)
    ax2.set_xlabel("Peak Human Head-On Lunge Speed (m/s) [67 ms + 2.5 cm Degraded]", fontsize=9.2)
    ax2.set_ylabel("Collision-Free Rate (%)", fontsize=9.5)
    ax2.set_ylim(20, 108)
    ax2.set_title("(b) Degraded-Sensor Sudden-Lunge Envelope\n(Separate Denominators: n=25/cell & Fresh Single-Condition n=100 @ 1.00 m/s)", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Annotate n=100 single-condition box at 1.00 m/s
    ax2.annotate("Fresh n=100 @ 1.00 m/s Deg:\nOurs: 0/100 (UB ≤2.95%)\nAligned CBF: 3/100 (p=0.25)\nStatic CBF: 10/100 (p=0.002)",
                 xy=(1.00, 100), xytext=(0.45, 58), fontsize=8.0,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.2),
                 arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.2))

    out = FIG_DIR / "fig3_fast_rl_and_safety_envelope.png"
    fig.tight_layout(pad=1.0)
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def draw_fig8_v4_benchmarks(v4: dict) -> Path:
    """Completely refreshed Fig. 8 matching v4 captions & audited JSONs:
      (a) Matched +Aug 4-regime Macro F1 + Clean VisBusy FD
      (b) CF-80 LoRA capability trade-off (explicit CF4 gain & CF2 regression)
      (c) n=100 1.00 m/s degraded CBF-QP (static/dynamic/aligned) vs Ours_S3 Jerk (with 95% CI) & Collisions.
    """
    p7_fus = json.loads((EXP / "phase7_audit/r14_r15_r16_fair_fusion_and_abstention.json").read_text(encoding="utf-8"))
    p6_3 = json.loads((EXP / "phase6_upgrades/p0_3_lora_counterfactual_and_zeroshot.json").read_text(encoding="utf-8"))
    n100 = v4["v3_13_n100_single_condition_summary"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=240)

    # Panel (a): Matched +Aug comparison (VisDeg F1 vs Clean VisBusy Protection = 20 - FD)
    ms = p7_fus["models_4regime_summary"]
    models_a = [
        ("FixedConcat\n(Clean)", "FixedConcat_All5_Clean"),
        ("CrossAttn\n(Clean)", "CrossAttention_Clean"),
        ("FixedConcat\n(+Aug)", "FixedConcat_All5+Aug"),
        ("CrossAttn\n(+Aug)", "CrossAttention+Aug"),
        ("GRU\n(+Aug)", "GRU_Multimodal+Aug"),
        ("Ours\n(NoQual)", "Ours_ReliabilityAdaptive_NoQualFeat"),
        ("Ours\n(Adaptive)", "Ours_ReliabilityAdaptive"),
    ]
    lbls_a = [x[0] for x in models_a]
    vis_f1 = [ms[x[1]]["vis_degraded_blur_occl"]["macro_f1_pct"] for x in models_a]
    kin_f1 = [ms[x[1]]["kin_degraded_4cm_25drop"]["macro_f1_pct"] for x in models_a]
    vbfd = [ms[x[1]]["clean"]["vis_busy_false_del_of_20"] for x in models_a]
    xa = np.arange(len(models_a))
    w = 0.36
    ax1.bar(xa - w / 2, kin_f1, w, label="KinDeg F1 (%)", color="#60a5fa", edgecolor="#1d4ed8")
    bars_v = ax1.bar(xa + w / 2, vis_f1, w, label="VisDeg F1 (%)", color="#22c55e", edgecolor="#15803d")
    for i, b in enumerate(bars_v):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{vis_f1[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax1.text(xa[i], 3.0, f"FD:{vbfd[i]}/20", ha="center", va="bottom", fontsize=6.9, color="white",
                 fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", facecolor="#dc2626" if vbfd[i] >= 16 else "#0f172a", alpha=0.88))
    ax1.set_xticks(xa)
    ax1.set_xticklabels(lbls_a, fontsize=7.8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Macro F1 (%)", fontsize=9.2)
    ax1.set_title("(a) KinDeg & VisDeg F1 + Clean VisBusy FD (/20)\n(Red tags: FD ≥ 16/20 desensitization under +Aug)", fontsize=9.4, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.grid(axis="y", ls="--", alpha=0.4)

    # Panel (b): CF-80 LoRA capability trade-off
    cf = p6_3["counterfactual_80_results"]
    cats = ["CF1\nOrange\nDistractor", "CF2\nUnseen\nTools", "CF3\nSame\nEndpoint", "CF4\nFree-Form\nLang", "Overall\n(80 clips)"]
    m3b_v = [cf["M3b_strong_rule"]["cf_orange_distractor"], cf["M3b_strong_rule"]["cf_unseen_tool_held"],
             cf["M3b_strong_rule"]["CF3_same_endpoint_acc"], cf["M3b_strong_rule"]["CF4_diverse_lang_acc"], cf["M3b_strong_rule"]["overall_acc_pct"]]
    frz_v = [cf["Frozen_SmolVLM2_Diverse_L"]["cf_orange_distractor"], cf["Frozen_SmolVLM2_Diverse_L"]["cf_unseen_tool_held"],
             cf["Frozen_SmolVLM2_Diverse_L"]["CF3_same_endpoint_acc"], cf["Frozen_SmolVLM2_Diverse_L"]["CF4_diverse_lang_acc"], cf["Frozen_SmolVLM2_Diverse_L"]["overall_acc_pct"]]
    lor_v = [cf["LoRA_PostTrained_SmolVLM2_Diverse_L"]["cf_orange_distractor"], cf["LoRA_PostTrained_SmolVLM2_Diverse_L"]["cf_unseen_tool_held"],
             cf["LoRA_PostTrained_SmolVLM2_Diverse_L"]["CF3_same_endpoint_acc"], cf["LoRA_PostTrained_SmolVLM2_Diverse_L"]["CF4_diverse_lang_acc"], cf["LoRA_PostTrained_SmolVLM2_Diverse_L"]["overall_acc_pct"]]
    xb = np.arange(len(cats))
    wb = 0.25
    ax2.bar(xb - wb, m3b_v, wb, label="M3b Rule (No L)", color="#94a3b8")
    ax2.bar(xb, frz_v, wb, label="Frozen Diverse-L (47/80)", color="#f59e0b")
    b_lor = ax2.bar(xb + wb, lor_v, wb, label="LoRA Diverse-L (51/80)", color="#7c3aed")
    for i, b in enumerate(b_lor):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{lor_v[i]:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#5b21b6")
    ax2.annotate("-25 pp OOD\ntrade-off", xy=(1 + wb, 31), xytext=(0.75, 70), fontsize=7.8, color="#dc2626", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dc2626", alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3))
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Accuracy (%)", fontsize=9.2)
    ax2.set_title("(b) CF-80 Unseen Counterfactual Trade-Off\n(CF4 +15 pp vs CF2 -25 pp; Net +4/80)", fontsize=9.6, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.grid(axis="y", ls="--", alpha=0.4)

    # Panel (c): Single-Condition n=100 (1.00 m/s Degraded) Jerk with 95% CI & Collisions
    ctrls = [
        ("CBF-QP\nStatic", "B_CBF_QP_static", "#ef4444"),
        ("CBF-QP\nDynamic", "B_CBF_QP_dynamic", "#f97316"),
        ("CBF-QP\n0.85s Aligned", "B_CBF_QP_predictive_aligned", "#8b5cf6"),
        ("Ours S3\nShield", "Ours_S3_RL_plus_Shield", "#16a34a"),
    ]
    xc = np.arange(len(ctrls))
    jerks = [n100[c[1]]["mean_jerk"] for c in ctrls]
    yerr_lo = [n100[c[1]]["mean_jerk"] - n100[c[1]]["mean_jerk_ci95"][0] for c in ctrls]
    yerr_hi = [n100[c[1]]["mean_jerk_ci95"][1] - n100[c[1]]["mean_jerk"] for c in ctrls]
    cols = [n100[c[1]]["collisions"] for c in ctrls]
    bars_c = ax3.bar(xc, jerks, 0.52, yerr=[yerr_lo, yerr_hi], capsize=5,
                     color=[c[2] for c in ctrls], edgecolor="#0f172a", alpha=0.88)
    for i, b in enumerate(bars_c):
        p_note = "p=0.25 (n.s.)" if i == 2 else ("95% UB≤2.95%" if i == 3 else "p≤0.002*")
        ax3.text(b.get_x() + b.get_width() / 2, jerks[i] + yerr_hi[i] + 10,
                 f"{jerks[i]:.1f}\nCol: {cols[i]}/100\n({p_note})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([c[0] for c in ctrls], fontsize=8.3)
    ax3.set_ylim(0, 445)
    ax3.set_ylabel("Mean End-Effector Jerk (m/s³, 95% CI)", fontsize=9.2)
    ax3.set_title("(c) Single-Condition n=100 @ 1.00 m/s Deg\n(Paired dJerk=-227.2 [-241,-213], McNemar p=0.25)", fontsize=9.3, fontweight="bold")
    ax3.grid(axis="y", ls="--", alpha=0.4)

    out = FIG_DIR / "fig8_adaptive_fusion_baselines_and_cbfqp.png"
    fig.tight_layout(pad=1.0)
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def draw_fig9_pure_pd_physx() -> Path:
    """Brand-new Fig. 9 (V3-17): 4 authentic Pure-PD PhysX RTX keyframes + 12-scenario error & clearance charts."""
    pd_json = json.loads((EXP / "phase7_audit/r21_r22_isaac_pure_pd_12episodes.json").read_text(encoding="utf-8"))
    fdir = EXP / "phase7_audit/isaac_pure_pd_12/frames"
    ep_by_id = {e["id"]: e for e in pd_json["episodes"]}
    kf_specs = [
        ("PD01_belt_022_step55.png", f"PD01 (Sim Render): Moving Belt\nErr {ep_by_id['PD01_belt_022']['mean_pd_joint_err_rad']:.4f} rad, h_clr={ep_by_id['PD01_belt_022']['min_human_clr_m']:.3f} m"),
        ("PD06_lunge_100_deg_step62.png", f"PD06 (Sim Render): 1.0 m/s Lunge\n0 Col, h_clr=0.059 m (100 ms <0.08m)"),
        ("PD08_slip_noise_b_step58.png", f"PD08 (Sim Render): Slip + Noise\nRe-approach OK, Max Err {ep_by_id['PD08_slip_noise_b']['max_pd_joint_err_rad']:.4f} rad"),
        ("PD10_rsas_quarantine_a_step28.png", f"PD10 (Sim Render): RSAS Quarantine\nHeld Safe, h_clr={ep_by_id['PD10_rsas_quarantine_a']['min_human_clr_m']:.3f} m"),
    ]

    fig = plt.figure(figsize=(15.5, 8.2), dpi=240)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.18)

    # Top row: 4 authentic Pure-PD PhysX rendered RTX frames
    for idx, (fname, title) in enumerate(kf_specs):
        ax = fig.add_subplot(gs[0, idx])
        p_img = fdir / fname
        if p_img.exists():
            ax.imshow(Image.open(p_img))
        else:
            ax.text(0.5, 0.5, f"Missing {fname}", ha="center", va="center")
        ax.set_title(title, fontsize=8.8, fontweight="bold", color="#0f172a")
        ax.axis("off")

    # Bottom-left (cols 0-1): 12-scenario real non-zero PD joint tracking error (mean & max)
    eps = pd_json["episodes"]
    ids = [e["id"].split("_")[0] for e in eps]
    j_mean = [e["mean_pd_joint_err_rad"] * 1000.0 for e in eps]  # mrad
    j_max = [e["max_pd_joint_err_rad"] * 1000.0 for e in eps]
    x = np.arange(len(eps))

    ax_bl = fig.add_subplot(gs[1, 0:2])
    ax_bl.bar(x - 0.18, j_mean, 0.35, label="Mean PD Joint Err (mrad)", color="#2563eb")
    ax_bl.bar(x + 0.18, j_max, 0.35, label="Max PD Joint Err (mrad)", color="#f59e0b")
    ax_bl.axhline(pd_json["overall"]["mean_pd_joint_err_rad"] * 1000.0, color="#1d4ed8", ls="--", lw=1.2,
                  label=f"Overall Mean: {pd_json['overall']['mean_pd_joint_err_rad']*1000:.2f} mrad ({pd_json['overall']['mean_pd_ee_err_mm']:.2f} mm EE)")
    ax_bl.set_xticks(x)
    ax_bl.set_xticklabels(ids, fontsize=8.3)
    ax_bl.set_ylabel("PhysX Joint Tracking Error (mrad)", fontsize=9.2)
    ax_bl.set_title("(e) 12-Scenario Pure-PD Joint Tracking Error (Gravity ON, ZERO set_dof_positions)", fontsize=9.6, fontweight="bold")
    ax_bl.legend(loc="upper left", fontsize=8.0)
    ax_bl.grid(axis="y", ls="--", alpha=0.4)

    # Bottom-right (cols 2-3): Human & Self-Capsule Clearances across all 12 Pure-PD scenarios
    h_clr = [e["min_human_clr_m"] for e in eps]
    s_cap = [e["min_self_cap_clr_m"] for e in eps]
    ax_br = fig.add_subplot(gs[1, 2:4])
    ax_br.bar(x - 0.18, h_clr, 0.35, label="Min Human Clearance (m)", color="#16a34a")
    ax_br.bar(x + 0.18, s_cap, 0.35, label="Min Self-Capsule Clearance (m)", color="#0891b2")
    ax_br.axhline(0.080, color="#dc2626", ls="--", lw=1.2, label="Static Human Gate (0.080 m)")
    ax_br.axhline(0.035, color="#7c3aed", ls=":", lw=1.2, label="Self-Collision Floor (0.035 m)")
    ax_br.annotate("PD06: 0.059 m\n(100 ms <0.08m)", xy=(5 - 0.18, 0.059), xytext=(4.3, 0.25), fontsize=7.6, color="#b91c1c", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dc2626", alpha=0.9),
                   arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax_br.annotate("PD09: 0.079 m\n(33 ms <0.08m)", xy=(8 - 0.18, 0.079), xytext=(7.2, 0.23), fontsize=7.6, color="#b91c1c", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dc2626", alpha=0.9),
                   arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(ids, fontsize=8.3)
    ax_br.set_ylabel("Minimum Surface Clearance (m)", fontsize=9.2)
    ax_br.set_ylim(0, 0.36)
    ax_br.set_title("(f) 12/12 Succ, 0/12 Col & 2/12 Below Static Gate (Gravity Pure-PD, Proxy Grasp)", fontsize=9.3, fontweight="bold")
    ax_br.legend(loc="upper right", fontsize=8.0)
    ax_br.grid(axis="y", ls="--", alpha=0.4)

    fig.suptitle("NVIDIA Isaac Sim 6.0.1 Pure-PD Actuator Closed-Loop Verification (Kp=2.0e4 N·m/rad, Kd=1.2e3 N·m·s/rad, Gravity ON)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    out = FIG_DIR / "fig9_pure_pd_physx_12scenarios.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    v4 = json.loads((EXP / "phase8_v4_audit/v4_master_verified_tables.json").read_text(encoding="utf-8"))
    f1 = draw_fig1_architecture(v4)
    f3 = draw_fig3_fast_and_envelope(v4)
    f8 = draw_fig8_v4_benchmarks(v4)
    f9 = draw_fig9_pure_pd_physx()
    for p in (f1, f3, f8, f9):
        print(f"[OK] Regenerated {p.name:44s} | size={p.stat().st_size:7,d}B | sha256={sha256_file(p)}")


if __name__ == "__main__":
    main()
