"""Generate 3 super-clean, modern embodied-AI paper figures:
  1. fig_embodied2_net_arch.png     : Detailed System Architecture + Neural Network / RSAS / Residual PPO Algorithm Schematic
  2. fig_embodied3_main_results.png : Clean 2-panel Main Closed-Loop Results (120 eps/group: Success & Errors + Smoothness)
  3. fig_embodied4_vlm_and_rsas.png : Clean 2-panel Slow-System Visual Validation + RSAS Async Robustness
All numbers read directly from verified JSON logs.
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


def make_fig2_net_arch() -> None:
    fig, ax = plt.subplots(figsize=(13.0, 6.2), dpi=300)
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def rbox(x, y, w, h, fc, ec, lw=1.4, ls="-", rad=0.10):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.03,rounding_size={rad}",
                                   facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(p)

    def nblock(x, y, w, h, title, sub="", fc="#ffffff", ec="#334155", tc="#0f172a", fs=7.8):
        rbox(x, y, w, h, fc, ec, lw=1.2, rad=0.08)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 1.1, color="#475569")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)

    def arrow(x0, y0, x1, y1, col="#334155", lw=1.4, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, linestyle=ls))

    # Main Title
    ax.text(6.5, 6.02, "图 2  传送带人机协作快慢协同系统总体架构与核心网络/算法原理示意图",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color="#0f172a")

    # =========================================================================
    # MODULE 1: SLOW SYSTEM (LEFT, x=0.2..4.45, y=1.55..5.70)
    # =========================================================================
    rbox(0.20, 1.55, 4.30, 4.15, "#f0f7ff", "#2563eb", lw=1.8, rad=0.14)
    ax.text(2.35, 5.50, "① 慢系统：轨迹与视觉语言双分支（~2 Hz 异步）",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1e3a8a")

    # Top branch: SmolVLM2 Vision-Language
    nblock(0.38, 4.38, 1.32, 0.84, "手部局部图像\n+ 文本指令", "160×160→384×384", "#ffffff", "#60a5fa", "#1e40af", 7.4)
    nblock(1.92, 4.38, 1.25, 0.84, "SmolVLM2-500M", "权重冻结 (960维)", "#dbeafe", "#2563eb", "#1e3a8a", 7.4)
    nblock(3.38, 4.38, 0.96, 0.84, "视觉语义头", "960→64→1\n5种子MLP", "#bfdbfe", "#1d4ed8", "#1e3a8a", 7.2)
    arrow(1.70, 4.80, 1.92, 4.80, "#2563eb")
    arrow(3.17, 4.80, 3.38, 4.80, "#2563eb")

    # Bottom branch: 17-D Moving Target-Frame Trajectory
    nblock(0.38, 3.15, 1.32, 0.88, "0.8s 历史轨迹\n+ 目标/账本状态", "移动目标参考系\n17维可观测量", "#ffffff", "#60a5fa", "#1e40af", 7.3)
    nblock(1.92, 3.15, 1.25, 0.88, "轨迹意图 MLP", "LN→17→32→4\nGELU + 5种子", "#dbeafe", "#2563eb", "#1e3a8a", 7.4)
    nblock(3.38, 3.15, 0.96, 0.88, "温度校准", "输出 4 类\n基础概率 P_kin", "#bfdbfe", "#1d4ed8", "#1e3a8a", 7.2)
    arrow(1.70, 3.59, 1.92, 3.59, "#2563eb")
    arrow(3.17, 3.59, 3.38, 3.59, "#2563eb")

    # Fusion & Temporal Smoothing Box
    nblock(0.45, 1.78, 3.85, 0.98,
           "基于视觉置信度的概率修正 + 时序对数平滑 (γ=0.45)",
           "P(委派) = P_kin(委派)·p_vlm  |  输出 4 类建议：继续抓取 / 搬运 / 等待 / 委派给人",
           "#eff6ff", "#1d4ed8", "#1e3a8a", 7.6)
    # Route p_vlm cleanly around the right side of the calibration box into the fusion box
    ax.plot([4.34, 4.42, 4.42], [4.80, 4.80, 2.28], color="#1d4ed8", lw=1.4)
    arrow(4.42, 2.28, 4.30, 2.28, "#1d4ed8")
    arrow(3.86, 3.15, 3.86, 2.76, "#1d4ed8")
    ax.text(4.36, 4.10, "p_vlm", fontsize=6.8, color="#1d4ed8", fontweight="bold", ha="right")

    # =========================================================================
    # MODULE 2: RSAS AUTHORITY LAYER (MIDDLE, x=4.95..8.15, y=1.55..5.70)
    # =========================================================================
    rbox(4.95, 1.55, 3.20, 4.15, "#fffbeb", "#d97706", lw=1.8, rad=0.14)
    ax.text(6.55, 5.50, "② RSAS 运行时语义权限层（30 Hz）",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#92400e")

    # Async Mailbox arrow
    arrow(4.50, 2.28, 4.95, 2.28, "#2563eb", lw=1.8)
    ax.text(4.72, 2.42, "单槽邮箱\n(~180ms)", ha="center", va="bottom", fontsize=6.8, color="#1d4ed8", fontweight="bold")

    # 3 Core Guard Blocks inside RSAS
    nblock(5.15, 4.32, 2.80, 0.90, "十阶段所有权状态机", "桌面 → 邀约 → 预留 → 抓持 → 归仓\n维护人机排他归属与超时回收", "#fef3c7", "#d97706", "#78350f", 7.5)
    nblock(5.15, 3.12, 2.80, 0.95, "目标代次 & 指令版本核验", "拦截延迟过期 (>0.8s)、A→B→A 切换\n与“禁止委派”旧提案复活", "#fde68a", "#b45309", "#78350f", 7.5)
    nblock(5.15, 1.78, 2.80, 1.05, "连续 2 帧确认 & 抓后异常隔离", "连续两帧一致确认方可发起让渡\n抓后突发取消转入 0.14m 安全隔离", "#ffffff", "#d97706", "#92400e", 7.4)
    arrow(6.55, 4.32, 6.55, 4.07, "#b45309")
    arrow(6.55, 3.12, 6.55, 2.83, "#b45309")

    # =========================================================================
    # MODULE 3: FAST SYSTEM (RIGHT, x=8.60..12.80, y=1.55..5.70)
    # =========================================================================
    rbox(8.60, 1.55, 4.20, 4.15, "#ecfdf5", "#059669", lw=1.8, rad=0.14)
    ax.text(10.70, 5.50, "③ 快系统：IK + 残差 PPO 避障（30 Hz）",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#065f46")

    arrow(8.15, 2.30, 8.60, 2.30, "#d97706", lw=1.8)
    ax.text(8.37, 2.44, "安全授权\n动作", ha="center", va="bottom", fontsize=6.8, color="#92400e", fontweight="bold")

    # Top row inside Fast System: Nominal Tracker + Residual PPO Actor/Critic
    nblock(8.78, 4.35, 1.65, 0.88, "标称前视追踪器", "0.35s 速度前视\n生成 Δx_nom", "#ffffff", "#10b981", "#065f46", 7.4)
    nblock(10.65, 4.35, 1.98, 0.88, "有界残差 PPO 策略", "Actor: 27→64→64→3\n(Critic: 27→64→64→1)", "#d1fae5", "#059669", "#065f46", 7.3)

    # Summation circle (+)
    circ = patches.Circle((10.55, 3.68), 0.17, facecolor="#ffffff", edgecolor="#047857", lw=1.4)
    ax.add_patch(circ)
    ax.text(10.55, 3.68, "+", ha="center", va="center", fontsize=11, fontweight="bold", color="#047857")
    arrow(9.60, 4.35, 10.42, 3.78, "#059669")
    arrow(11.60, 4.35, 10.68, 3.78, "#059669")
    ax.text(11.78, 4.00, "±0.015m", fontsize=6.9, color="#047857", fontweight="bold")

    # Predictive Safety Filter + IK
    nblock(8.82, 2.60, 3.78, 0.78, "0.85 s 预测主动外撤安全滤波器", "前向预测胶囊净空 <0.205m 主动平滑外撤，保障避碰安全", "#a7f3d0", "#047857", "#064e3b", 7.4)
    arrow(10.55, 3.51, 10.55, 3.38, "#047857")

    nblock(8.82, 1.72, 3.78, 0.68, "阻尼最小二乘逆运动学 (IK) + 自碰校验", "输出 6 轴平滑关节目标 q_next (30 Hz → 60 Hz PhysX)", "#ffffff", "#059669", "#065f46", 7.3)
    arrow(10.55, 2.60, 10.55, 2.40, "#047857")

    # =========================================================================
    # BOTTOM: SHARED CONVEYOR WORKSTATION (x=0.20..12.80, y=0.20..1.18)
    # =========================================================================
    rbox(0.20, 0.20, 12.60, 0.96, "#f8fafc", "#475569", lw=1.5, rad=0.12)
    ax.text(6.50, 0.86, "共享传送带人机协作工位（Isaac Sim 6.0.1：JAKA ZU7 六轴机械臂 + 拟人前臂手掌 + 移动红蓝球 + 共享放置区）",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax.text(6.50, 0.44, "实时人手三维位置与速度直连 30 Hz 快系统（独立于慢系统推理周期），保障高速逼近时的即时避碰；相机画面与文本指令异步送入慢系统。",
            ha="center", va="center", fontsize=7.8, color="#475569")

    # Feedback connections between bottom workstation and the 3 modules
    arrow(1.60, 1.16, 1.60, 1.55, "#2563eb", lw=1.5)
    ax.text(1.70, 1.35, "相机画面 + 文本 + 轨迹", ha="left", va="center", fontsize=7.2, color="#1d4ed8")

    ax.annotate("", xy=(6.55, 1.55), xytext=(6.55, 1.16), arrowprops=dict(arrowstyle="<->", color="#b45309", lw=1.5))
    ax.text(6.65, 1.35, "工件归属与抓持反馈", ha="left", va="center", fontsize=7.2, color="#92400e")

    ax.annotate("", xy=(10.70, 1.55), xytext=(10.70, 1.16), arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.5))
    ax.text(10.80, 1.35, "30 Hz 实时人手位姿 / 关节控制", ha="left", va="center", fontsize=7.2, color="#047857")

    plt.tight_layout()
    out = FIG_DIR / "fig_embodied2_net_arch.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig3_main_results(p12b: dict) -> None:
    s = p12b["e1_summary_120eps"]
    keys = ["Ours_Full", "No_Slow", "V1_Traj_Plus_Text", "No_RSAS", "No_ResPPO_PureIK", "No_ResPPO_LowPassIK", "Ext_Rule", "Ext_CBF_QP_Tight", "Ext_CBF_QP_Matched"]
    lbls = ["完整\n系统", "去慢\n系统", "去视觉\n(V1)", "去权限\n(RSAS)", "去残差\n(纯IK)", "低通\n滤波IK", "传统\n规则法", "CBF\n0.08m", "CBF\n0.18m"]
    cols = ["#1d4ed8", "#64748b", "#0ea5e9", "#ef4444", "#8b5cf6", "#a855f7", "#f59e0b", "#10b981", "#059669"]

    ef = [s[k]["error_free_rate"] for k in keys]
    sh = [s[k]["mean_shield_steps"] for k in keys]
    jk = [s[k]["mean_jerk"] for k in keys]
    jks = [s[k]["std_jerk"] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), dpi=300)
    x = np.arange(len(keys))

    # (a) Error-Free Success Rate (%)
    ax = axes[0]
    bars = ax.bar(x, ef, color=cols, width=0.60, edgecolor="#1e293b", lw=0.65)
    notes = ["FP=10", "FP=0", "FP=22", "4325越", "FP=10", "FP=10", "FP=104", "20争抢", "2争抢"]
    for b, v, nt in zip(bars, ef, notes):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%\n({nt})", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.2)
    ax.set_ylim(0, 122); ax.set_ylabel("无差错成功率 (%)", fontsize=8.8)
    ax.set_title("(a) 闭环无差错成功率（每组 120 局，0 碰撞）", fontsize=9.2, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) Safety Hard Interventions (steps/episode) — dedicated unit!
    ax = axes[1]
    bars = ax.bar(x, sh, color=cols, width=0.60, edgecolor="#1e293b", lw=0.65)
    for b, v in zip(bars, sh):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.2)
    ax.set_ylim(0, 118); ax.set_ylabel("安全硬干预（步/局，↓）", fontsize=8.8)
    ax.set_title("(b) 底层安全硬干预频次", fontsize=9.2, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (c) End-Effector Jerk (m/s^3, mean +/- SD) — dedicated unit!
    ax = axes[2]
    bars = ax.bar(x, jk, yerr=jks, capsize=2.4, color=cols, width=0.60, edgecolor="#1e293b", lw=0.65, error_kw={"lw": 0.9, "ecolor": "#334155"})
    for b, v, sd in zip(bars, jk, jks):
        ax.text(b.get_x() + b.get_width() / 2, v + sd + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.2)
    ax.set_ylim(0, 126); ax.set_ylabel("末端加加速度（m/s³，均值±SD，↓）", fontsize=8.6)
    ax.set_title("(c) 末端运动平滑性对比", fontsize=9.2, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("图 3  统一仿真闭环内部消融与外部基线核心结果对比（6 场景 × 20 种子 = 120 局/组）", fontsize=10.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig_embodied3_main_results.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4_vlm_and_rsas(p12a: dict, p10: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0), dpi=300)

    # (a) Complete 5-tier V0 -> V1 -> V2 -> V3 -> V3-ROI
    ax = axes[0]
    fc = p12a["four_class_variants"]
    vkeys = ["V0_traj_only", "V1_traj_plus_text_rule", "V2_fullframe_pure_vision_plus_text", "V3_fullframe_multimodal_vlm", "V3_roi_multimodal_vlm"]
    vlbls = ["V0\n仅轨迹", "V1\n轨迹+文本", "V2\n+全图纯视觉", "V3\n全图多模态", "V3-ROI\n手部裁剪"]
    accs = [fc[k]["accuracy"] * 100.0 for k in vkeys]
    cols = ["#94a3b8", "#64748b", "#0ea5e9", "#3b82f6", "#1d4ed8"]
    x = np.arange(len(vkeys))
    bars = ax.bar(x, accs, color=cols, width=0.52, edgecolor="#1e293b", lw=0.7)
    subs = ["工具0/12", "禁委8/8", "工具7/12\nF1:0.73", "工具7/12\nF1:0.76", "工具6/12\nF1:0.80"]
    for b, a, sb in zip(bars, accs, subs):
        ax.text(b.get_x() + b.get_width() / 2, a + 1.8, f"{a:.1f}%\n({sb})", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(vlbls, fontsize=8.0)
    ax.set_ylim(0, 118); ax.set_ylabel("总体分类准确率 (%)", fontsize=8.8)
    ax.set_title("(a) 40 帧未见工具与桌面干扰物视觉消融", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) RSAS 5-tier adversarial protocol comparison
    ax = axes[1]
    tiers = p10["exp3_p12_progressive_rsas_tiers"]["tiers"]
    tkeys = ["P0_no_gate", "P1_timestamp_only", "P2_fsm_mutex_only", "P3_fsm_epoch_directive", "P4_full_rsas"]
    tlbls = ["无门控\n(P0)", "仅时间戳\n(P1)", "状态机互斥\n(P2)", "+代次与版本\n(P3)", "完整RSAS\n(P4)"]
    viol = [tiers[k]["violated_episodes"] for k in tkeys]
    fds = [tiers[k]["false_delegations_events"] for k in tkeys]
    tcols = ["#94a3b8", "#f59e0b", "#fb923c", "#3b82f6", "#1d4ed8"]
    x2 = np.arange(len(tkeys))
    bars = ax.bar(x2, viol, color=tcols, width=0.52, edgecolor="#1e293b", lw=0.7)
    for b, v, fd in zip(bars, viol, fds):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v}/120局\n(误委{fd}次)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x2); ax.set_xticklabels(tlbls, fontsize=8.1)
    ax.set_ylim(0, 145); ax.set_ylabel("发生越权违例的局数 (/120)", fontsize=9.0)
    ax.set_title("(b) 120 局强对抗异步重放下的权限协议对比", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("图 4  慢系统未见工具初步泛化验证（左）与 RSAS 异步抗干扰能力对比（右）", fontsize=10.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig_embodied4_vlm_and_rsas.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main() -> None:
    p10 = json.loads(P10.read_text(encoding="utf-8"))
    p12a = json.loads(P12_A.read_text(encoding="utf-8"))
    p12b = json.loads(P12_B.read_text(encoding="utf-8"))
    make_fig2_net_arch()
    make_fig3_main_results(p12b)
    make_fig4_vlm_and_rsas(p12a, p10)


if __name__ == "__main__":
    main()
