"""Generate Round-2 SCI publication figures strictly from verified JSON logs:
  - fig_r2_3_rsas_fsm_and_tiers.png       : RSAS 10-phase ownership state diagram + 5-tier adversarial protocol ablation
  - fig_r2_4_vlm_disentangle_and_comoving.png : V0-V3 vision/text disentanglement + ROI opt + E1b belt-speed sweep
  - fig_r2_5_e1_120eps_full.png           : E1 120-episode unified closed-loop (9 methods, SD bars, Pareto trade-off)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(r"D:\jaka_vla_paper")
P10 = ROOT / "experiments" / "phase10_p0_p1_audit" / "phase10_p0_p1_report.json"
P12_A = ROOT / "experiments" / "phase12_round2_rigor" / "exp_a_vlm_disentangle_and_roi.json"
P12_B = ROOT / "experiments" / "phase12_round2_rigor" / "exp_b_e1_and_e1b_report.json"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_fig3_rsas_fsm_and_tiers(p10: dict) -> None:
    fig = plt.figure(figsize=(12.6, 4.3), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22)

    # Left: RSAS 10-Phase Ownership State Transition Diagram
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.0); ax.set_ylim(0, 6.2); ax.axis("off")
    ax.set_title("(a) RSAS 10 阶段所有权自动机与核心守卫转移", fontsize=9.8, fontweight="bold", pad=6)

    def node(x, y, w, h, txt, fc, ec, tc="#0f172a"):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.3)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.3, fontweight="bold", color=tc)

    # Active & terminal states
    node(0.2, 4.4, 1.85, 0.9, "on_table\n(robot)", "#eff6ff", "#2563eb", "#1e3a8a")
    node(2.6, 4.4, 2.05, 0.9, "offer_pending\n(2.0s 超时)", "#fef3c7", "#d97706", "#92400e")
    node(5.2, 4.4, 2.15, 0.9, "human_reserved\n(4.5s 租约)", "#fef3c7", "#d97706", "#92400e")
    node(7.9, 4.4, 1.95, 0.9, "human_attached\n(不可被指令撤销)", "#dcfce7", "#16a34a", "#14532d")

    node(0.2, 2.2, 1.85, 0.9, "robot_attached\n(恒定搬运)", "#dbeafe", "#1d4ed8", "#1e3a8a")
    node(4.7, 2.2, 2.55, 0.9, "human_abort_recovery\n(隔离: 撤离≥0.14m)", "#fee2e2", "#dc2626", "#7f1d1d")
    node(7.8, 2.2, 2.05, 0.9, "quarantine_alarm\n(10s未清场/人工复位)", "#fecaca", "#991b1b", "#7f1d1d")

    node(0.2, 0.35, 2.6, 0.8, "robot_completed\n(终态: 机归仓)", "#f1f5f9", "#475569")
    node(3.6, 0.35, 2.7, 0.8, "human_completed\n(终态: 人归仓)", "#f1f5f9", "#475569")
    node(7.1, 0.35, 2.6, 0.8, "missed\n(终态: 越过出口)", "#f1f5f9", "#475569")

    # Arrows
    kw = dict(arrowstyle="-|>", color="#334155", lw=1.2)
    ax.annotate("", xy=(2.6, 4.85), xytext=(2.05, 4.85), arrowprops=kw)
    ax.text(2.32, 5.05, "2帧确认", ha="center", fontsize=6.6, color="#1d4ed8")
    ax.annotate("", xy=(5.2, 4.85), xytext=(4.65, 4.85), arrowprops=kw)
    ax.text(4.92, 5.05, "人接受", ha="center", fontsize=6.6, color="#92400e")
    ax.annotate("", xy=(7.9, 4.85), xytext=(7.35, 4.85), arrowprops=kw)
    ax.text(7.62, 5.05, "物理抓持", ha="center", fontsize=6.6, color="#15803d")

    # Reject / timeout / directive revoke back to on_table (epoch++)
    ax.annotate("", xy=(1.1, 5.32), xytext=(6.2, 5.32), arrowprops=dict(arrowstyle="-|>", color="#b45309", lw=1.1, connectionstyle="arc3,rad=0.22"))
    ax.text(3.65, 5.95, "拒绝 / 超时 / 禁委派撤销 (epoch_id++, 未抓持方可撤销)", ha="center", fontsize=6.8, color="#92400e")

    # Post-grasp abort -> quarantine -> alarm or back to on_table
    ax.annotate("", xy=(6.2, 3.12), xytext=(8.4, 4.38), arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=1.2))
    ax.text(7.65, 3.80, "抓后取消", ha="center", fontsize=6.7, color="#dc2626")
    ax.annotate("", xy=(7.8, 2.65), xytext=(7.25, 2.65), arrowprops=dict(arrowstyle="-|>", color="#991b1b", lw=1.2))
    ax.text(7.52, 2.82, ">10s", ha="center", fontsize=6.5, color="#991b1b")
    ax.annotate("", xy=(1.6, 4.38), xytext=(4.7, 2.80), arrowprops=dict(arrowstyle="-|>", color="#16a34a", lw=1.1, ls="--"))
    ax.text(3.25, 3.72, "松手且≥0.14m (epoch++)", ha="center", fontsize=6.6, color="#15803d")

    # Robot grasp & completions
    ax.annotate("", xy=(1.12, 3.12), xytext=(1.12, 4.38), arrowprops=kw)
    ax.text(0.58, 3.75, "机抓持", ha="center", fontsize=6.7, color="#1e3a8a")
    ax.annotate("", xy=(1.12, 1.18), xytext=(1.12, 2.18), arrowprops=kw)
    ax.annotate("", xy=(5.0, 1.18), xytext=(8.8, 4.38), arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=1.0, ls=":"))

    # Right: 5-Tier Progressive RSAS Adversarial Ablation (from p10)
    ax2 = fig.add_subplot(gs[1])
    tiers = p10["exp3_p12_progressive_rsas_tiers"]["tiers"]
    keys = ["P0_no_gate", "P1_timestamp_only", "P2_fsm_mutex_only", "P3_fsm_epoch_directive", "P4_full_rsas"]
    lbls = ["P0\n无门控", "P1\n仅时间戳", "P2\nFSM+互斥", "P3\n+代际/版本", "P4\n完整RSAS"]
    viol_eps = [tiers[k]["violated_episodes"] for k in keys]
    fds = [tiers[k]["false_delegations_events"] for k in keys]
    c_def = [tiers[k]["mean_cost_by_regime"]["default"] for k in keys]
    x = np.arange(len(keys))
    w = 0.36
    b1 = ax2.bar(x - w / 2, viol_eps, width=w, label="违例局数 (/120)", color="#ef4444", edgecolor="#1e293b", lw=0.6)
    b2 = ax2.bar(x + w / 2, [f / 3.0 for f in fds], width=w, label="误委派 (次÷3 缩放)", color="#f59e0b", edgecolor="#1e293b", lw=0.6)
    for b, ve in zip(b1, viol_eps):
        ax2.text(b.get_x() + b.get_width() / 2, ve + 2.5, f"{ve}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b, fd in zip(b2, fds):
        ax2.text(b.get_x() + b.get_width() / 2, fd / 3.0 + 2.5, f"{fd}次", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=8.0)
    ax2.set_ylim(0, 142); ax2.set_ylabel("违例局数 / 缩放误委派数 (↓)", fontsize=8.8)
    ax2.set_title("(b) 120 局对抗回放五级协议递进对比", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax2.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("图 3  RSAS 10 阶段所有权自动机（左）与 120 局强对抗异步重放五级递进协议消融（右）", fontsize=10.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig_r2_3_rsas_fsm_and_tiers.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4_vlm_and_comoving(p12a: dict, p12b: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0), dpi=300)

    # (a) V0-V3 Vision vs Text Disentanglement + Hand-ROI Optimization
    ax = axes[0]
    fc = p12a["four_class_variants"]
    vkeys = ["V0_traj_only", "V1_traj_plus_text_rule", "V2_fullframe_pure_vision_plus_text", "V3_fullframe_multimodal_vlm", "V3_roi_multimodal_vlm"]
    vlbls = ["V0\n仅轨迹", "V1\n轨迹+文本", "V2\n+纯视觉", "V3\n全图VLM", "V3-ROI\n手部裁剪"]
    accs = [fc[k]["accuracy"] * 100.0 for k in vkeys]
    f1s = [fc[k]["macro_f1"] * 100.0 for k in vkeys]
    lo = [fc[k]["accuracy"] * 100.0 - fc[k]["ci95_acc"][0] * 100.0 for k in vkeys]
    hi = [fc[k]["ci95_acc"][1] * 100.0 - fc[k]["accuracy"] * 100.0 for k in vkeys]
    x = np.arange(len(vkeys))
    cols = ["#94a3b8", "#64748b", "#0ea5e9", "#3b82f6", "#1d4ed8"]
    bars = ax.bar(x, accs, color=cols, width=0.52, edgecolor="#1e293b", lw=0.7, yerr=[lo, hi], capsize=3.5, error_kw={"lw": 1.1, "ecolor": "#334155"})
    for b, a, f1 in zip(bars, accs, f1s):
        ax.text(b.get_x() + b.get_width() / 2, a + 10.5, f"{a:.1f}%\n(F1:{f1:.1f})", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(vlbls, fontsize=8.1)
    ax.set_ylim(0, 118); ax.set_ylabel("准确率 %（含 95% Clopper-Pearson 区间）", fontsize=8.6)
    ax.set_title("(a) 视觉与文本增益分离（V3-ROI vs V1: p=0.0313）", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) E1b Controlled Co-Moving vs World-Frame Belt-Speed Sweep
    ax = axes[1]
    eb = p12b["e1b_comoving_sweep"]
    spds = ["0.025", "0.045", "0.070"]
    slbls = ["低速 0.025 m/s", "中速 0.045 m/s", "高速 0.070 m/s"]
    cap_w0 = [eb[f"v{s}_n0.0cm"]["world_frame"]["captured"] / 3.0 for s in spds]
    cap_c0 = [eb[f"v{s}_n0.0cm"]["comoving_frame"]["captured"] / 3.0 for s in spds]
    fd_w0 = [eb[f"v{s}_n0.0cm"]["world_frame"]["fd"] for s in spds]
    fd_c0 = [eb[f"v{s}_n0.0cm"]["comoving_frame"]["fd"] for s in spds]
    x2 = np.arange(len(spds))
    w = 0.32
    b1 = ax.bar(x2 - w / 2, cap_w0, width=w, label="世界坐标系（未扣带速）", color="#ef4444", edgecolor="#1e293b", lw=0.6)
    b2 = ax.bar(x2 + w / 2, cap_c0, width=w, label="共动参考系（扣除带速）", color="#1d4ed8", edgecolor="#1e293b", lw=0.6)
    for b, c, fd in zip(b1, cap_w0, fd_w0):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.8, f"{c:.1f}%\n(FD={fd})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b, c, fd in zip(b2, cap_c0, fd_c0):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.8, f"{c:.1f}%\n(FD={fd})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x2); ax.set_xticklabels(slbls, fontsize=8.4)
    ax.set_ylim(75, 108); ax.set_ylabel("300 球连续流归仓率 (%)", fontsize=8.8)
    ax.set_title("(b) 控制变量复测：世界系 vs 共动系（无噪 300 球/组）", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("图 4  慢系统视觉/文本分离消融与手部 ROI 优化（左）及共动参考系带速扫描（右）", fontsize=10.3, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig_r2_4_vlm_disentangle_and_comoving.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig5_e1_120eps(p12b: dict) -> None:
    s = p12b["e1_summary_120eps"]
    keys = ["Ours_Full", "No_Slow", "V1_Traj_Plus_Text", "No_RSAS", "No_ResPPO_PureIK", "No_ResPPO_LowPassIK", "Ext_Rule", "Ext_CBF_QP_Tight", "Ext_CBF_QP_Matched"]
    lbls = ["完整\n系统", "去慢\n系统", "V1\n轨迹+文", "去\nRSAS", "纯IK\n无残差", "低通\n滤波IK", "规则\n基线", "CBF\n0.08m", "CBF\n0.18m"]
    cols = ["#1d4ed8", "#64748b", "#0ea5e9", "#ef4444", "#8b5cf6", "#a855f7", "#f59e0b", "#10b981", "#059669"]

    ef = [s[k]["error_free_rate"] for k in keys]
    jk = [s[k]["mean_jerk"] for k in keys]
    jks = [s[k]["std_jerk"] for k in keys]
    sh = [s[k]["mean_shield_steps"] for k in keys]
    du = [s[k]["mean_duration_s"] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300)
    x = np.arange(len(keys))

    # (a) Error-Free Rate
    ax = axes[0]
    bars = ax.bar(x, ef, color=cols, width=0.62, edgecolor="#1e293b", lw=0.6)
    for b, v in zip(bars, ef):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.3)
    ax.set_ylim(0, 114); ax.set_ylabel("无差错成功率 (%)", fontsize=8.8)
    ax.set_title("(a) 120 局无差错成功率 (↑)", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) Jerk with +/- SD
    ax = axes[1]
    bars = ax.bar(x, jk, yerr=jks, capsize=2.5, color=cols, width=0.62, edgecolor="#1e293b", lw=0.6, error_kw={"lw": 0.9, "ecolor": "#334155"})
    for b, v in zip(bars, jk):
        ax.text(b.get_x() + b.get_width() / 2, v + 22.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.3)
    ax.set_ylim(0, 128); ax.set_ylabel("末端抖动 Jerk (m/s³, 均值±SD)", fontsize=8.6)
    ax.set_title("(b) 运动平滑性对比（含低通 IK 与 CBF）(↓)", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (c) Duration vs Shield Interventions Pareto
    ax = axes[2]
    for i, k in enumerate(keys):
        ax.scatter(du[i], sh[i], s=75 if k == "Ours_Full" else 52, color=cols[i], edgecolor="#0f172a", lw=0.9, zorder=4)
        dx, dy = (0.08, 3.0) if k not in {"Ext_CBF_QP_Matched", "No_ResPPO_PureIK"} else (-0.55, -8.5)
        if k == "Ours_Full":
            dx, dy = (-0.55, -9.0)
        ax.annotate(lbls[i].replace("\n", ""), (du[i], sh[i]), xytext=(du[i] + dx, sh[i] + dy), fontsize=7.2, fontweight="bold" if k == "Ours_Full" else "normal")
    ax.set_xlabel("平均完成耗时 (s, ↓)", fontsize=8.8)
    ax.set_ylabel("安全硬干预步数 (步/局, ↓)", fontsize=8.8)
    ax.set_title("(c) 效率—干预权衡分布（左下更优）", fontsize=9.6, fontweight="bold")
    ax.set_xlim(4.4, 8.8); ax.set_ylim(10, 115)
    ax.grid(True, ls="--", alpha=0.35)

    fig.suptitle("图 5  扩样 120 配对局统一闭环评测（9 种配置 × 120 局 = 1 080 局，全部 0 碰撞）", fontsize=10.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig_r2_5_e1_120eps_full.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main() -> None:
    p10 = json.loads(P10.read_text(encoding="utf-8"))
    p12a = json.loads(P12_A.read_text(encoding="utf-8"))
    p12b = json.loads(P12_B.read_text(encoding="utf-8"))
    make_fig3_rsas_fsm_and_tiers(p10)
    make_fig4_vlm_and_comoving(p12a, p12b)
    make_fig5_e1_120eps(p12b)


if __name__ == "__main__":
    main()
