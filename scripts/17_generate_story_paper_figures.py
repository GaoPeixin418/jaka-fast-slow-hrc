"""Generate 4 crystal-clear, jargon-free Chinese figures for the story-driven revised paper:
  1. fig_story1_workstation_4frames.png  : 4 real Isaac Sim 3D storyboard frames (articulated hand + unseen tool + distractor)
  2. fig_story2_architecture.png         : Clean 3-module Fast-Slow architecture (SmolVLM2 + RSAS + IK+Residual PPO)
  3. fig_story3_internal_ablation.png    : Internal ablation (5 configs: Success Rate, Collab Errors, Shield & Jerk)
  4. fig_story4_external_comparison.png  : External baselines + Anti-Shortcut Unseen-Tool Generalization
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

ROOT = Path(r"D:\jaka_vla_paper")
P11_DIR = ROOT / "experiments" / "phase11_unified_smolvlm_closedloop"
STORY_DIR = P11_DIR / "storyboard_hd"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_fig1_storyboard() -> None:
    items = [
        (STORY_DIR / "story_S1_empty_hand_distractor.png", "(a) 空手接手 + 桌面卡尺干扰物\nSmolVLM2 确认空手 → 安全委派"),
        (STORY_DIR / "story_S2_unseen_tool_pass.png", "(b) 手持未见绿色卡尺经过\n识别手部占用 → 保守等待不误让"),
        (STORY_DIR / "story_S6_fast_intrusion.png", "(c) 人手快速横穿作业通道\nIK+残差PPO 平滑主动避让"),
        (STORY_DIR / "story_S1_done.png", "(d) 人机分工完成双球归仓\n各自送入绿色共享放置区"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.65), dpi=300)
    for ax, (p, cap) in zip(axes, items):
        im = Image.open(p).convert("RGB")
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(1.2)
        ax.set_title(cap, fontsize=8.8, fontweight="bold", pad=6, color="#0f172a")
        im.close()
    fig.suptitle("图 1  真实 Isaac Sim 3D 协作工位与拟人前臂-手掌/未见工具实景闭环连环帧", fontsize=10.8, fontweight="bold", y=1.03)
    plt.tight_layout()
    out = FIG_DIR / "fig_story1_workstation_4frames.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig2_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.5), dpi=300)
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc="#0f172a"):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                   facecolor=fc, edgecolor=ec, linewidth=1.7)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=tc)
        off = 0.66 if "\n" in title else 0.46
        ax.text(x + w / 2, y + h - off, body, ha="center", va="top", fontsize=8.3, color="#334155", linespacing=1.36)

    ax.text(5.7, 4.30, "面向传送带人机协作分拣的快慢协同控制架构（全闭环实测运行）",
            ha="center", va="center", fontsize=11.6, fontweight="bold", color="#0f172a")

    box(0.25, 2.25, 2.95, 1.75,
        "慢系统：SmolVLM2 + 轻量语义头\n（~2 Hz 异步大脑）",
        "• 冻结 SmolVLM2 编码画面+口头指令\n• 识别空手接手 / 手持工具 / 禁委派\n• 结合 17 维共动人手轨迹意图头\n• 输出 4 类建议：继续/等待/委派/搬运",
        "#eff6ff", "#2563eb", "#1e3a8a")

    box(3.95, 2.25, 3.15, 1.75,
        "权限桥接层：RSAS 安全门卫\n（30 Hz 确定性把关）",
        "• 拦截过期与跨目标切换旧提案\n• 响应口头“禁止委派”版本更新\n• 维护目标归属互斥（防人机争抢）\n• 连续 2 帧一致确认方可让渡",
        "#fef3c7", "#d97706", "#92400e")

    box(7.85, 2.25, 3.30, 1.75,
        "快系统：IK 追踪 + 残差 PPO\n（30 Hz 实时小脑）",
        "• IK 标称追踪移动传送带目标球\n• 有界残差 PPO 提前微调绕行轨迹\n• 0.85 s 预测主动外撤保护（0 碰撞）\n• 输出平滑关节指令（低抖动 Jerk）",
        "#ecfdf5", "#059669", "#065f46")

    ax.annotate("", xy=(3.95, 3.12), xytext=(3.20, 3.12), arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2.0))
    ax.text(3.57, 3.24, "异步建议\n(~180ms)", ha="center", va="bottom", fontsize=7.6, color="#1d4ed8", fontweight="bold")

    ax.annotate("", xy=(7.85, 3.12), xytext=(7.10, 3.12), arrowprops=dict(arrowstyle="-|>", color="#d97706", lw=2.0))
    ax.text(7.47, 3.24, "安全授权\n动作指令", ha="center", va="bottom", fontsize=7.6, color="#92400e", fontweight="bold")

    box(0.25, 0.30, 10.90, 1.35,
        "共享传送带协作工位（Isaac Sim 6.0.1：JAKA ZU7 机械臂 + 拟人前臂手掌 + 移动红蓝球 + 共享放置区）",
        "实时相机画面与口头指令送入慢系统理解语义；实时人手 3D 位置与速度直连 30 Hz 快系统确保物理安全无延迟。\n"
        "快慢解耦意义：慢系统专注“看懂意图与指令”，RSAS 兜底“异步延迟不乱套”，快系统专注“丝滑避障与精准抓取”。",
        "#f1f5f9", "#475569")

    ax.annotate("", xy=(1.72, 2.25), xytext=(1.72, 1.65), arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=1.6))
    ax.text(1.82, 1.95, "相机画面 + 指令 + 轨迹", ha="left", va="center", fontsize=7.8, color="#1d4ed8")

    ax.annotate("", xy=(5.52, 2.25), xytext=(5.52, 1.65), arrowprops=dict(arrowstyle="<->", color="#b45309", lw=1.6))
    ax.text(5.62, 1.95, "目标归属与抓持状态", ha="left", va="center", fontsize=7.8, color="#92400e")

    ax.annotate("", xy=(9.50, 2.25), xytext=(9.50, 1.65), arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.6))
    ax.text(9.60, 1.95, "30 Hz 实时避障与抓取", ha="left", va="center", fontsize=7.8, color="#047857")

    plt.tight_layout()
    out = FIG_DIR / "fig_story2_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig3_internal_ablation(rep: dict) -> None:
    s = rep["summary"]
    keys = ["Ours_Full", "No_Slow", "No_VLM", "No_RSAS", "No_ResPPO"]
    lbls = ["完整系统\n(本文)", "去慢系统\n(仅快控)", "去视觉\n(仅轨迹)", "去权限层\n(无RSAS)", "去残差PPO\n(纯IK)"]
    cols = ["#1d4ed8", "#64748b", "#f59e0b", "#ef4444", "#8b5cf6"]

    ok = [s[k]["clean_success_rate"] for k in keys]
    fd = [s[k]["false_delegations"] for k in keys]
    sh = [s[k]["mean_shield_steps"] for k in keys]
    jk = [s[k]["mean_jerk"] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), dpi=300)
    x = np.arange(len(keys))

    # (a) Clean success rate
    ax = axes[0]
    bars = ax.bar(x, ok, color=cols, width=0.56, edgecolor="#1e293b", linewidth=0.7)
    for b, v in zip(bars, ok):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_ylim(0, 118); ax.set_ylabel("无差错任务成功率 (%)", fontsize=9.2)
    ax.set_title("(a) 闭环无差错成功率 (↑ 越高越好)", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) False delegations (with RSAS unauth note)
    ax = axes[1]
    bars = ax.bar(x, fd, color=cols, width=0.56, edgecolor="#1e293b", linewidth=0.7)
    for i, (b, v) in enumerate(zip(bars, fd)):
        txt = f"{v}次\n(+868越权)" if keys[i] == "No_RSAS" else f"{v}次"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_ylim(0, 8.2); ax.set_ylabel("误委派次数 (24 局)", fontsize=9.2)
    ax.set_title("(b) 协作错误：误委派与越权 (↓ 越低越好)", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (c) Shield hard interventions & Jerk
    ax = axes[2]
    w = 0.34
    b1 = ax.bar(x - w / 2, sh, width=w, label="安全硬干预 (步/局)", color="#0ea5e9", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(x + w / 2, jk, width=w, label="末端抖动 Jerk (m/s³)", color="#f97316", edgecolor="#1e293b", linewidth=0.6)
    for b, v in zip(b1, sh):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    for b, v in zip(b2, jk):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_ylim(0, 108); ax.set_ylabel("干预步数 / 抖动 Jerk", fontsize=9.2)
    ax.set_title("(c) 避障平滑性：硬干预与抖动 (↓ 越低越好)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("图 3  实验一：内部消融对比（24 局真实 Isaac Sim + SmolVLM2 闭环，全部 0 碰撞）", fontsize=10.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig_story3_internal_ablation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4_external_and_generalization(rep: dict) -> None:
    s = rep["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), dpi=300)

    # (a) External baselines comparison
    ax = axes[0]
    lbls = ["完整系统\n(本文快慢协同)", "传统规则法\n(距离+速度阈值)", "经典避障基线\n(0.85s CBF-QP)", "纯端到端学习\n(BC / 纯PPO)"]
    ok = [s["Ours_Full"]["clean_success_rate"], s["Ext_Rule"]["clean_success_rate"], s["Ext_CBF_QP"]["clean_success_rate"], 0.0]
    errs = [0, s["Ext_Rule"]["false_delegations"], s["Ext_CBF_QP"]["snatches"], 0]
    notes = ["0 误委派\n0 争抢", "21 次误委派", "4 次争抢", "移动抓取\n0/60 完成"]
    cols = ["#1d4ed8", "#f59e0b", "#10b981", "#94a3b8"]
    x = np.arange(len(lbls))
    bars = ax.bar(x, ok, color=cols, width=0.52, edgecolor="#1e293b", linewidth=0.7)
    for b, v, nt in zip(bars, ok, notes):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}%\n({nt})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.3)
    ax.set_ylim(0, 124); ax.set_ylabel("无差错任务成功率 (%)", fontsize=9.2)
    ax.set_title("(a) 实验二：外部主流方法闭环对比", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) Anti-shortcut unseen-tool generalization (Stage 2 test set, N=40)
    ax = axes[1]
    cats = ["总体准确率\n(N=40)", "未见手持工具\n(卡尺/扫码枪)", "空手+桌面干扰\n(防颜色捷径)", "口头禁委派\n指令理解"]
    vlm_vals = [85.0, 66.7, 91.7, 100.0]
    trj_vals = [65.0, 50.0, 91.7, 25.0]
    x2 = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x2 - w / 2, vlm_vals, width=w, label="SmolVLM2 + 轻量语义头", color="#1d4ed8", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(x2 + w / 2, trj_vals, width=w, label="去掉视觉（仅轨迹坐标）", color="#94a3b8", edgecolor="#1e293b", linewidth=0.6)
    for b, v in zip(b1, vlm_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    for b, v in zip(b2, trj_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9)
    ax.set_xticks(x2); ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 118); ax.set_ylabel("分类准确率 (%)", fontsize=9.2)
    ax.set_title("(b) 防过拟合验证：未见工具、桌面干扰物与口头指令", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("图 4  外部对比实验结果（左）与 SmolVLM2 未见工具防过拟合泛化验证（右）", fontsize=10.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig_story4_external_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main() -> None:
    rep = json.loads((P11_DIR / "stage3_unified_closedloop_report.json").read_text(encoding="utf-8"))
    make_fig1_storyboard()
    make_fig2_architecture()
    make_fig3_internal_ablation(rep)
    make_fig4_external_and_generalization(rep)


if __name__ == "__main__":
    main()
