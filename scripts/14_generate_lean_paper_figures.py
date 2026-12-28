"""Generate 3 crisp, publication-grade 300-DPI Chinese figures for the lean, focused paper:
  1. fig_lean2_architecture.png   : Clean 100% closed-loop asynchronous 3-layer architecture (Obs-17 Galilean + RSAS + Fast Control)
  2. fig_lean3_rsas_tiers.png     : RSAS 10-phase lifecycle + 5-tier progressive protocol baselines (P0..P4) & 3-regime cost
  3. fig_lean4_belt_comp_3noise.png: Belt-compensated high-speed conveyor stream across 0.0 / 1.5 / 3.0 cm noise
Reads directly from D:\jaka_vla_paper\experiments\phase10_p0_p1_audit\phase10_p0_p1_report.json.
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
REP_PATH = ROOT / "experiments" / "phase10_p0_p1_audit" / "phase10_p0_p1_report.json"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_fig2_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.6), dpi=300)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#0f172a"):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                                   facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=9.6, fontweight="bold", color=title_c)
        body_offset = 0.68 if "\n" in title else 0.48
        ax.text(x + w / 2, y + h - body_offset, body, ha="center", va="top", fontsize=8.0, color="#334155", linespacing=1.32)

    # Top title banner
    ax.text(5.6, 4.40, "面向异步感知的传送带人机协作三层闭环架构（100% 闭环验证，零仿真特权输入）",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0f172a")

    # Layer 1: Sensing & Conveyor State
    box(0.25, 2.35, 2.35, 1.75,
        "实时可观测量采集",
        "• 3D 人手追踪位置 w(t)\n• 传送带速度 v_belt 与工件位姿\n• 机械臂末端/关节状态 (q, ee)\n• 机器人侧账本 (归属/夹持)\n(已移除特权 human_available)",
        "#f8fafc", "#64748b")

    # Layer 2: Slow System (~3 Hz Async)
    box(2.90, 2.35, 2.50, 1.75,
        "慢系统 (~3 Hz 异步语义建议)",
        "• 共动参考系 r(t)=w(t)-g(t)\n• 17维严格可观测运动学特征\n• 5种子 MLP 集成 + 温度校准\n• 贝叶斯对数几率平滑 (γ=0.45)\n输出: 4类动作概率 + 置信度/熵",
        "#eff6ff", "#2563eb", "#1e3a8a")

    # Mailbox arrow
    ax.annotate("", xy=(2.90, 3.22), xytext=(2.60, 3.22),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.6))

    # Layer 3: RSAS (30 Hz Core Contribution)
    box(6.25, 2.35, 2.30, 1.75,
        "RSAS 运行时语义权限盾\n(30 Hz 确定性裁决核心)",
        "• 10阶段归属状态机\n• 单调代际号 epoch_id\n• 指令版本 directive_version\n• 抓后取消隔离 (≥0.14 m)\n• 7级门控 + 连续2帧确认",
        "#fef3c7", "#d97706", "#92400e")

    ax.annotate("", xy=(6.25, 3.22), xytext=(5.40, 3.22),
                arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=1.8))
    ax.text(5.82, 3.35, "单槽邮箱\n(异步延迟)", ha="center", va="bottom", fontsize=7.4, color="#1d4ed8")

    # Layer 4: Fast Control & Predictive Shield (30 Hz)
    box(9.15, 2.35, 1.85, 1.75,
        "30 Hz 快控与安全盾",
        "• 标称前视跟踪器\n• 有界 3D 残差 PPO\n  (±0.015 m 降干预)\n• 0.85 s 预测主动外撤\n• 阻尼最小二乘 IK",
        "#ecfdf5", "#059669", "#065f46")

    ax.annotate("", xy=(9.15, 3.22), xytext=(8.55, 3.22),
                arrowprops=dict(arrowstyle="-|>", color="#d97706", lw=1.8))
    ax.text(8.85, 3.35, "授权动作", ha="center", va="bottom", fontsize=7.4, color="#92400e")

    # Bottom: Direct 30 Hz Fast Safety Path + Physical Workstation
    box(0.25, 0.35, 10.75, 1.35,
        "30 Hz 物理安全直通回路与传送带共享工位（JAKA ZU7 六轴机械臂 + 移动目标流 + 共享放置区）",
        "实时人手位姿与速度直连 30 Hz 快控层（绕过慢系统异步延迟），执行 0.85 s 多连杆胶囊前向推演与主动外撤安全过滤；\n"
        "RSAS 将「语义建议」与「物理执行授权」严格解耦：仅当消息新鲜 (≤0.80 s)、目标/代际/指令版本匹配且未处于隔离态时，方可触发任务让渡。",
        "#f1f5f9", "#334155")

    # Direct bypass arrow from Sensing -> Bottom -> Fast Control
    ax.annotate("", xy=(1.42, 1.70), xytext=(1.42, 2.35),
                arrowprops=dict(arrowstyle="-|>", color="#059669", lw=1.6, ls="--"))
    ax.annotate("", xy=(10.02, 2.35), xytext=(10.02, 1.70),
                arrowprops=dict(arrowstyle="-|>", color="#059669", lw=1.6))
    ax.text(1.52, 2.02, "30 Hz 实时人手直通", ha="left", va="center", fontsize=7.6, color="#047857", fontweight="bold")
    ax.text(9.92, 2.02, "关节目标 q_next\n(60 Hz PhysX)", ha="right", va="center", fontsize=7.6, color="#047857", fontweight="bold")

    # Feedback arrow from Workstation to RSAS
    ax.annotate("", xy=(7.42, 2.35), xytext=(7.42, 1.70),
                arrowprops=dict(arrowstyle="<->", color="#b45309", lw=1.5))
    ax.text(7.52, 2.02, "归属状态/指令版本/抓持确认", ha="left", va="center", fontsize=7.5, color="#92400e")

    plt.tight_layout()
    out = FIG_DIR / "fig_lean2_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig3_rsas_tiers(rep: dict) -> None:
    tiers = rep["exp3_p12_progressive_rsas_tiers"]["tiers"]
    keys = ["P0_no_gate", "P1_timestamp_only", "P2_fsm_mutex_only", "P3_fsm_epoch_directive", "P4_full_rsas"]
    labels = ["P0\n无门控", "P1\n仅时间戳", "P2\nFSM+互斥", "P3\n+代际/版本", "P4\n完整RSAS"]
    fds = [tiers[k]["false_delegations_events"] for k in keys]
    unauth = [tiers[k]["total_unauth_events"] for k in keys]
    viol_eps = [tiers[k]["violated_episodes"] for k in keys]
    c_def = [tiers[k]["mean_cost_by_regime"]["default"] for k in keys]
    c_safe = [tiers[k]["mean_cost_by_regime"]["safety_heavy"] for k in keys]
    c_thr = [tiers[k]["mean_cost_by_regime"]["throughput_heavy"] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), dpi=300)
    x = np.arange(len(keys))
    cols = ["#94a3b8", "#f59e0b", "#fb923c", "#3b82f6", "#1d4ed8"]

    # (a) False Delegations
    ax = axes[0]
    bars = ax.bar(x, fds, color=cols, width=0.58, edgecolor="#1e293b", linewidth=0.7)
    for b, v in zip(bars, fds):
        ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("误委派总次数 (120 局)", fontsize=9.2)
    ax.set_title("(a) 强对抗异步重放下误委派次数 (↓)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, max(fds) * 1.18)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) Unauthorized Events & Violated Episodes
    ax = axes[1]
    bars = ax.bar(x, viol_eps, color=cols, width=0.58, edgecolor="#1e293b", linewidth=0.7)
    for b, ve, ue in zip(bars, viol_eps, unauth):
        ax.text(b.get_x() + b.get_width() / 2, ve + 3, f"{ve}/120局\n({ue}次)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("发生越权违例的局数 (/120)", fontsize=9.2)
    ax.set_title("(b) 越权违例局数与总事件数 (↓)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 145)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (c) 3-Regime Cost Sensitivity
    ax = axes[2]
    w = 0.25
    ax.bar(x - w, c_def, width=w, label="默认权重", color="#2563eb", edgecolor="#1e293b", linewidth=0.5)
    ax.bar(x, c_safe, width=w, label="安全优先权重", color="#dc2626", edgecolor="#1e293b", linewidth=0.5)
    ax.bar(x + w, c_thr, width=w, label="吞吐优先权重", color="#059669", edgecolor="#1e293b", linewidth=0.5)
    for i in range(len(keys)):
        ax.text(x[i] - w, c_def[i] + 0.5, f"{c_def[i]:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("单局加权综合代价 J (↓)", fontsize=9.2)
    ax.set_title("(c) 三类代价权重敏感性对比 (↓)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, max(c_safe) * 1.18)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("图 3  五级递进 RSAS 权限协议基线对比（120 配对局：650 ms 延迟 + 15% 丢包 + A→B→A 重放 + 局中禁委派切换）",
                 fontsize=10.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig_lean3_rsas_tiers.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4_belt_comp(rep: dict) -> None:
    bn = rep["exp2_p03_belt_compensated_stream"]["by_noise"]
    noises = ["0.0cm", "1.5cm", "3.0cm"]
    nlbls = ["无噪 (0.0 cm)", "中等噪声 (1.5 cm)", "高噪声 (3.0 cm)"]
    groups = [
        ("M1_fast_only", "M1 仅快层", "#94a3b8"),
        ("M2_wait_only", "M2 仅等待", "#64748b"),
        ("M3b_rule_comp_obs", "M3b 补偿规则", "#f59e0b"),
        ("M6_old_18d_nocomp", "M6 旧版(未补带速)", "#ef4444"),
        ("M6_v2_obs17_comp", "M6-v2 本文(17维+带速补偿)", "#1d4ed8"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), dpi=300)
    x = np.arange(len(noises))
    w = 0.155

    # (a) Capture Rate (%)
    ax = axes[0]
    for i, (gk, glbl, col) in enumerate(groups):
        vals = [bn[nk][gk]["capture_rate"] * 100.0 for nk in noises]
        offs = x + (i - 2) * w
        bars = ax.bar(offs, vals, width=w, label=glbl, color=col, edgecolor="#1e293b", linewidth=0.5)
        for b, v in zip(bars, vals):
            if gk in {"M6_v2_obs17_comp", "M1_fast_only"}:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(nlbls, fontsize=8.5)
    ax.set_ylim(68, 102)
    ax.set_ylabel("团队归仓成功率 (%)", fontsize=9.2)
    ax.set_title("(a) 团队归仓率 (M1 存在 17 次争抢)", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) False Delegations (300 balls)
    ax = axes[1]
    for i, (gk, glbl, col) in enumerate(groups):
        vals = [bn[nk][gk]["false_delegations"] for nk in noises]
        offs = x + (i - 2) * w
        bars = ax.bar(offs, vals, width=w, label=glbl, color=col, edgecolor="#1e293b", linewidth=0.5)
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(nlbls, fontsize=8.5)
    ax.set_ylim(0, 54)
    ax.set_ylabel("误委派总次数 (/300 球)", fontsize=9.2)
    ax.set_title("(b) 误委派次数：带速补偿大幅削减 (↓)", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (c) Total Collaborative Cost J
    ax = axes[2]
    for i, (gk, glbl, col) in enumerate(groups):
        vals = [bn[nk][gk]["total_cost_J"] for nk in noises]
        offs = x + (i - 2) * w
        bars = ax.bar(offs, vals, width=w, label=glbl, color=col, edgecolor="#1e293b", linewidth=0.5)
        for b, v in zip(bars, vals):
            if gk in {"M6_old_18d_nocomp", "M6_v2_obs17_comp", "M2_wait_only"}:
                ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(nlbls, fontsize=8.5)
    ax.set_ylim(0, 215)
    ax.set_ylabel("综合协作代价 J = 3FD+2.5Sn+Miss (↓)", fontsize=9.0)
    ax.set_title("(c) 综合协作代价跨噪声对比 (↓)", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, fontsize=8.4, frameon=True)
    fig.suptitle("图 4  高速连续传送带流（0.062–0.078 m/s，每档 25 班次 × 12 球 = 300 球/组）三档噪声匹配评测",
                 fontsize=10.3, fontweight="bold", y=1.15)
    plt.tight_layout()
    out = FIG_DIR / "fig_lean4_belt_comp_3noise.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main() -> None:
    rep = json.loads(REP_PATH.read_text(encoding="utf-8"))
    make_fig2_architecture()
    make_fig3_rsas_tiers(rep)
    make_fig4_belt_comp(rep)


if __name__ == "__main__":
    main()
