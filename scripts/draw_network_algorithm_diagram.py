"""Draw a classic academic neural-network & algorithm structure diagram (inspired by
the SAC schematic style with neuron-mesh icons, rollout buffer cylinder, stacked
ensemble cards, explicit loss equations, backpropagation dashed arrows, and legend).

Strictly faithful to the project's actual networks and algorithms:
  - Fast Control: Residual PPO (Actor 27->64->64->3, Critic 27->64->64->1,
    8-env on-policy rollout buffer, GAE, L_CLIP & L_VF backpropagation,
    in-loop nominal tracking u_IK + 0.85 s predictive safety shield).
  - Slow Semantic & RSAS: Frozen SmolVLM2-500M (5x960->PCA 20) + 3xMLP Visual
    ensemble, 18-D Trajectory 3xMLP ensemble, 12->24->2 Quality Gate MLP
    (offline fusion boundary), and 30 Hz RSAS authority bridge.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT_ZH = Path(r"D:\jaka_vla_paper\paper\figures_zh_final\fig_network_algorithm_schematic.png")
OUT_EN = Path(r"D:\jaka_vla_paper\paper\figures_en_final\fig_network_algorithm_schematic.png")
OUT_ARTIFACT = Path(r"C:\Users\GPX\.gemini\antigravity\brain\f962b432-1d9d-4322-9d89-efd629ffa082\network_algorithm_schematic.png")

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
})

C_DARK = "#1E293B"
C_BLUE = "#0284C7"      # Actor / Policy
C_RED = "#B91C1C"       # Critic / Value
C_GREEN = "#15803D"     # Slow Semantic / Ensemble
C_PURPLE = "#6D28D9"    # Quality Gate / VLM
C_AMBER = "#B45309"     # RSAS
C_SLATE = "#475569"


def draw_mlp_icon(ax, x, y, w, h, layers=(4, 5, 5, 3), node_color="#22C55E",
                  out_colors=None, title="", subtitle="", border_color=C_DARK,
                  stacked=False, stack_label=""):
    """Draw a miniature node-and-edge neural network card (optionally stacked for ensembles)."""
    if stacked:
        # Back card 2
        ax.add_patch(Rectangle((x + 0.016, y + 0.016), w, h, facecolor="#F8FAFC",
                               edgecolor=border_color, linewidth=1.1, zorder=2))
        # Back card 1
        ax.add_patch(Rectangle((x + 0.008, y + 0.008), w, h, facecolor="#F8FAFC",
                               edgecolor=border_color, linewidth=1.1, zorder=3))
        if stack_label:
            ax.text(x + w + 0.013, y + h + 0.013, stack_label, fontsize=7.0,
                    fontweight="bold", color=border_color, ha="right", va="top", zorder=6)

    # Front card
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF",
                           edgecolor=border_color, linewidth=1.3, zorder=4))

    # Draw nodes & edges inside card
    pad_x = w * 0.14
    pad_y_top = h * 0.16
    pad_y_bot = h * 0.16
    xs = np.linspace(x + pad_x, x + w - pad_x, len(layers))
    coords = []
    for li, n_nodes in enumerate(layers):
        ys = np.linspace(y + pad_y_bot, y + h - pad_y_top, n_nodes) if n_nodes > 1 else [y + h / 2]
        coords.append([(xs[li], yy) for yy in ys])

    # Edges
    for li in range(len(layers) - 1):
        for (x1, y1) in coords[li]:
            for (x2, y2) in coords[li + 1]:
                ec = "#CBD5E1" if li < len(layers) - 2 else "#94A3B8"
                ax.plot([x1, x2], [y1, y2], color=ec, linewidth=0.55, zorder=5)

    # Nodes
    r_x = min(w, h) * 0.048
    for li, pts in enumerate(coords):
        for ni, (nx, ny) in enumerate(pts):
            fc = node_color
            if li == len(layers) - 1 and out_colors is not None:
                fc = out_colors[ni % len(out_colors)]
            elif li == 0:
                fc = "#64748B"
            ax.add_patch(Ellipse((nx, ny), r_x * 1.15, r_x * 1.85, facecolor=fc,
                                 edgecolor="white", linewidth=0.4, zorder=6))

    if title:
        ax.text(x + w / 2, y + h + (0.024 if stacked else 0.010), title,
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=border_color, zorder=7)
    if subtitle:
        ax.text(x + w / 2, y - 0.010, subtitle, ha="center", va="top",
                fontsize=7.0, color=C_SLATE, zorder=7)


def draw_cylinder(ax, x, y, w, h, label="", color="#1E293B"):
    """Draw a classic database / rollout buffer cylinder icon."""
    eh = h * 0.22
    # Body
    ax.add_patch(Rectangle((x, y + eh / 2), w, h - eh, facecolor=color, edgecolor="white", linewidth=0.8, zorder=4))
    # Horizontal disk rings
    for frac in (0.38, 0.68):
        ax.add_patch(Ellipse((x + w / 2, y + eh / 2 + (h - eh) * frac), w, eh * 0.7,
                             facecolor="none", edgecolor="#94A3B8", linewidth=0.8, zorder=5))
    # Bottom ellipse
    ax.add_patch(Ellipse((x + w / 2, y + eh / 2), w, eh, facecolor=color, edgecolor="white", linewidth=0.8, zorder=4))
    # Top ellipse
    ax.add_patch(Ellipse((x + w / 2, y + h - eh / 2), w, eh, facecolor="#334155", edgecolor="white", linewidth=0.9, zorder=6))
    if label:
        ax.text(x + w / 2, y + h + 0.010, label, ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C_DARK, zorder=7)


def arr(ax, x1, y1, x2, y2, color=C_DARK, ls="-", lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=11.5,
        color=color, linestyle=ls, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=8
    ))


def ortho_arr(ax, pts, color=C_DARK, ls="-", lw=1.4):
    """Draw clean orthogonal polyline ending with an arrowhead."""
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                color=color, linestyle=ls, linewidth=lw, zorder=7)
    arr(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, ls=ls, lw=lw)


def draw_diagram(lang: str, out_paths: list[Path]) -> None:
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    fig, ax = plt.subplots(figsize=(14.6, 8.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    zh = (lang == "zh")
    fig.suptitle(
        "异步快慢分层网络结构与残差 PPO—RSAS 算法原理示意图" if zh
        else "Asynchronous Fast–Slow Network Architecture and Residual PPO–RSAS Algorithm Schematic",
        fontsize=12.6 if zh else 12.2, fontweight="bold", y=0.975, color=C_DARK
    )

    # 1. TOP-LEFT DASHED BOX
    ax.add_patch(FancyBboxPatch((0.025, 0.595), 0.365, 0.325, boxstyle="round,pad=0.008,rounding_size=0.022",
                                facecolor="#F8FAFC", edgecolor=C_DARK, linestyle="--", linewidth=1.3, zorder=1))
    ax.text(0.207, 0.930,
            "30 Hz 环境交互与安全滤波阶段 (8 并行仿真)" if zh else "30 Hz Environment Interaction & Safety Shield Phase (8 Envs)",
            ha="center", va="bottom", fontsize=8.6 if zh else 8.0, fontweight="bold", color=C_BLUE)

    ax.add_patch(FancyBboxPatch((0.045, 0.805), 0.175, 0.088, boxstyle="round,pad=0.005,rounding_size=0.010",
                                facecolor="#1E293B", edgecolor="#0F172A", linewidth=1.2, zorder=4))
    ax.text(0.1325, 0.858, "快控执行器 (30 Hz)" if zh else "Fast Controller (30 Hz)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="white", zorder=5)
    ax.text(0.1325, 0.825, "u_IK + 残差 a_t + 0.85s 安全盾" if zh else "u_IK + Res a_t + 0.85s Shield",
            ha="center", va="center", fontsize=6.8, color="#CBD5E1", zorder=5)

    ax.add_patch(FancyBboxPatch((0.045, 0.625), 0.175, 0.095, boxstyle="round,pad=0.005,rounding_size=0.010",
                                facecolor="#0284C7", edgecolor="#0369A1", linewidth=1.2, zorder=4))
    ax.text(0.1325, 0.684, "传送带协作环境" if zh else "Conveyor HRC Env",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="white", zorder=5)
    ax.text(0.1325, 0.648, "JAKA ZU7 + 移动球 + 动态人手" if zh else "JAKA ZU7 + Moving Parts + Hand",
            ha="center", va="center", fontsize=6.6, color="#E0F2FE", zorder=5)

    draw_cylinder(ax, 0.295, 0.635, 0.068, 0.135,
                  label="PPO Rollout\nBuffer\n(229,376 步)" if zh else "PPO Rollout\nBuffer\n(229,376 steps)",
                  color="#1E293B")

    arr(ax, 0.1325, 0.803, 0.1325, 0.722, C_DARK, lw=1.6)
    ax.text(0.142, 0.762, "u_safe → q_cmd", fontsize=7.4, fontweight="bold", color=C_DARK, va="center")
    arr(ax, 0.222, 0.672, 0.293, 0.672, C_DARK, lw=1.5)
    ax.text(0.257, 0.692, "s_t, a_t, r_t", fontsize=7.2, fontweight="bold", color=C_DARK, ha="center")
    ax.text(0.257, 0.650, "s_{t+1}, d_t", fontsize=7.0, color=C_SLATE, ha="center")

    # 2. BOTTOM-LEFT & CENTER: RESIDUAL PPO
    draw_mlp_icon(
        ax, 0.115, 0.315, 0.145, 0.135,
        layers=(5, 6, 6, 3), node_color="#22C55E",
        out_colors=["#0284C7", "#0284C7", "#0284C7"],
        title="Residual PPO Actor π_θ",
        subtitle="27 → 64(Tanh) → 64(Tanh) → 3",
        border_color=C_BLUE
    )
    draw_mlp_icon(
        ax, 0.345, 0.315, 0.145, 0.135,
        layers=(5, 6, 6, 1), node_color="#86EFAC",
        out_colors=["#DC2626"],
        title="Residual PPO Critic V_φ",
        subtitle="27 → 64(Tanh) → 64(Tanh) → 1",
        border_color=C_RED
    )

    ortho_arr(ax, [(0.312, 0.633), (0.312, 0.520), (0.188, 0.520), (0.188, 0.453)], C_BLUE, lw=1.4)
    ax.text(0.248, 0.530, "s_t (27 维几何状态)" if zh else "s_t (27-D State)", fontsize=7.4, fontweight="bold", color=C_BLUE, ha="center")

    ortho_arr(ax, [(0.342, 0.633), (0.342, 0.520), (0.418, 0.520), (0.418, 0.453)], C_RED, lw=1.4)
    ax.text(0.418, 0.530, "s_t, r_t, s_{t+1}", fontsize=7.4, fontweight="bold", color=C_RED, ha="center")

    ax.text(0.070, 0.515, "a_t ∈ [-1,1]³\n(部署 <0.05 ms)" if zh else "a_t ∈ [-1,1]³\n(<0.05 ms)",
            fontsize=7.1, fontweight="bold", color=C_BLUE, ha="left", va="center")
    ortho_arr(ax, [(0.113, 0.382), (0.058, 0.382), (0.058, 0.593)], C_BLUE, lw=1.35, ls="-")

    ax.add_patch(FancyBboxPatch((0.268, 0.065), 0.385, 0.165, boxstyle="round,pad=0.006,rounding_size=0.012",
                                facecolor="#FFFDF7", edgecolor="#CBD5E1", linewidth=1.1, zorder=2))
    ax.text(0.460, 0.205,
            (r"优势估计 (GAE):  " if zh else r"GAE Advantage:  ") + r"$\hat{A}_t = \sum_l (\gamma\lambda)^l \delta_{t+l},\quad \delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$",
            ha="center", va="center", fontsize=7.6, color=C_DARK)
    ax.text(0.460, 0.150,
            (r"Actor 裁剪目标:  " if zh else r"Actor Objective:  ") + r"$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t(\theta)\hat{A}_t,\ \mathrm{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$",
            ha="center", va="center", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax.text(0.460, 0.095,
            (r"Critic 价值损失:  " if zh else r"Critic Value Loss:  ") + r"$L^{\mathrm{VF}}(\phi) = \mathbb{E}_t\left[(V_\phi(s_t) - \hat{R}_t)^2\right]$",
            ha="center", va="center", fontsize=7.6, color=C_RED, fontweight="bold")

    ortho_arr(ax, [(0.262, 0.365), (0.295, 0.365), (0.295, 0.233)], C_BLUE, lw=1.3)
    ax.text(0.302, 0.275, r"$\pi_\theta(a_t|s_t)$", fontsize=7.4, color=C_BLUE, ha="left")
    ortho_arr(ax, [(0.492, 0.365), (0.535, 0.365), (0.535, 0.233)], C_RED, lw=1.3)
    ax.text(0.542, 0.275, r"$V_\phi(s_t)$", fontsize=7.4, color=C_RED, ha="left")

    ortho_arr(ax, [(0.266, 0.148), (0.188, 0.148), (0.188, 0.280)], C_BLUE, ls="--", lw=1.5)
    ax.text(0.178, 0.195, "backpropagation\n(梯度更新 θ)" if zh else "backpropagation\n(update θ)",
            fontsize=7.3, fontweight="bold", color=C_BLUE, ha="right", va="center")
    ortho_arr(ax, [(0.418, 0.232), (0.418, 0.280)], C_RED, ls="--", lw=1.5)
    ax.text(0.425, 0.258, "backprop (更新 φ)" if zh else "backprop (update φ)",
            fontsize=7.0, fontweight="bold", color=C_RED, ha="left")

    # 3. TOP-RIGHT: SLOW MULTIMODAL ENSEMBLE
    ax.add_patch(FancyBboxPatch((0.435, 0.595), 0.540, 0.325, boxstyle="round,pad=0.008,rounding_size=0.022",
                                facecolor="#FAF5FF", edgecolor=C_PURPLE, linestyle="--", linewidth=1.2, zorder=1))
    ax.text(0.705, 0.930,
            "慢系统多模态语义网络（虚线内为离线评测；闭环运行 18 维轨迹集成）" if zh
            else "Slow Semantic Networks (Dashed: Offline Fusion; Closed-Loop: 18-D Traj. Ensemble)",
            ha="center", va="bottom", fontsize=8.5 if zh else 7.9, fontweight="bold", color=C_PURPLE)

    ax.add_patch(FancyBboxPatch((0.452, 0.790), 0.145, 0.100, boxstyle="round,pad=0.005,rounding_size=0.010",
                                facecolor="#EDE9FE", edgecolor=C_PURPLE, linewidth=1.3, zorder=4))
    ax.text(0.5245, 0.860, "冻结 SmolVLM2-500M" if zh else "Frozen SmolVLM2",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_PURPLE, zorder=5)
    ax.text(0.5245, 0.818, "5 帧 RGB + 文本指令\n5×960 维 → PCA 20 维" if zh else "5-Frame RGB + Prompt\n5×960-D → PCA 20-D",
            ha="center", va="center", fontsize=6.7, color=C_DARK, zorder=5)

    draw_mlp_icon(
        ax, 0.625, 0.785, 0.115, 0.095,
        layers=(4, 5, 4), node_color="#A78BFA",
        out_colors=["#6D28D9", "#6D28D9", "#6D28D9", "#6D28D9"],
        title="视觉 3×MLP 集成" if zh else "Visual 3×MLP",
        subtitle="20 → 48 → 4 (p_v)",
        border_color=C_PURPLE, stacked=True, stack_label="×3"
    )
    draw_mlp_icon(
        ax, 0.625, 0.618, 0.115, 0.092,
        layers=(4, 5, 4), node_color="#34D399",
        out_colors=["#15803D", "#15803D", "#15803D", "#15803D"],
        title="轨迹 3×MLP 集成" if zh else "Traj. 3×MLP",
        subtitle="18 → 32/48 → 4 (p_k)",
        border_color=C_GREEN, stacked=True, stack_label="×3"
    )
    draw_mlp_icon(
        ax, 0.455, 0.618, 0.125, 0.092,
        layers=(4, 4, 2), node_color="#FBBF24",
        out_colors=["#6D28D9", "#15803D"],
        title="在线质量门控 MLP" if zh else "Quality Gate MLP",
        subtitle="12 → 24 → 2 (r_v, r_k)",
        border_color=C_AMBER
    )
    ax.text(0.518, 0.754,
            "输入: 8维无真值健康 + 概率/熵" if zh else "In: 8-D Health + Prob/Entropy",
            fontsize=6.6, color=C_AMBER, ha="center")

    ax.add_patch(FancyBboxPatch((0.790, 0.625), 0.172, 0.255, boxstyle="round,pad=0.006,rounding_size=0.012",
                                facecolor="#FFFFFF", edgecolor=C_PURPLE, linewidth=1.2, zorder=4))
    ax.text(0.876, 0.855, "动态融合与指数平滑" if zh else "Dynamic Fusion & Filter",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_PURPLE, zorder=5)
    ax.text(0.876, 0.800, r"$\alpha = \frac{r_v}{r_v + r_k + \varepsilon}$", ha="center", va="center", fontsize=9.0, color=C_DARK, zorder=5)
    ax.text(0.876, 0.742, r"$p = \alpha p_v + (1-\alpha) p_k$", ha="center", va="center", fontsize=8.4, color=C_DARK, zorder=5)
    ax.text(0.876, 0.688, "双退化拒判:\n$r_v, r_k < 0.30$" if zh else "Dual Abstention:\n$r_v, r_k < 0.30$",
            ha="center", va="center", fontsize=7.1, color=C_RED, zorder=5)
    ax.text(0.876, 0.642, "对数平滑 (γ=0.45) → (C, H)" if zh else "Log-Prob (γ=0.45) → (C, H)",
            ha="center", va="center", fontsize=6.7, color=C_SLATE, zorder=5)

    arr(ax, 0.599, 0.835, 0.623, 0.835, C_PURPLE, lw=1.4)
    arr(ax, 0.758, 0.835, 0.788, 0.835, C_PURPLE, lw=1.4)
    arr(ax, 0.758, 0.675, 0.788, 0.715, C_GREEN, lw=1.4)
    ortho_arr(ax, [(0.582, 0.645), (0.602, 0.645), (0.602, 0.602), (0.774, 0.602), (0.774, 0.660), (0.788, 0.660)],
              C_AMBER, ls="-", lw=1.25)

    # 4. RIGHT-MIDDLE: 30 Hz RSAS
    ax.add_patch(FancyBboxPatch((0.685, 0.340), 0.285, 0.185, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#FFFBEB", edgecolor=C_AMBER, linewidth=1.7, zorder=4))
    ax.text(0.8275, 0.503, "30 Hz RSAS 运行时语义权限盾" if zh else "30 Hz RSAS Authority Shield",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#92400E", zorder=5)
    rsas_lines = (
        ["• 10 阶段所有权自动机 (BFS 35态 / 482态零违例)",
         "• 单调 epoch_id 拦截 A→B→A 过期旧提案",
         "• directive_version 联动撤销 (物理抓持 > 指令撤销)",
         "• 鲜活 ≤0.80s / C≥0.72, H≤0.62 / 连续 2 帧确认"]
        if zh else
        ["• 10-Phase Ownership Automaton (BFS 35/482 states)",
         "• Monotonic epoch_id blocks A→B→A stale replay",
         "• directive_version revocation (Grasp > Revoke)",
         "• Age ≤0.80s / C≥0.72, H≤0.62 / 2-frame streak"]
    )
    for idx, line in enumerate(rsas_lines):
        ax.text(0.8275, 0.455 - idx * 0.034, line, ha="center", va="center",
                fontsize=7.0, color="#92400E" if idx == 3 else C_DARK,
                fontweight="bold" if idx == 3 else "normal", zorder=5)

    arr(ax, 0.876, 0.623, 0.876, 0.527, C_AMBER, lw=1.7)
    ax.text(0.884, 0.565, "单槽非阻塞邮箱\n(a_raw, C, H, epoch)" if zh else "1-Slot Mailbox\n(a_raw, C, H, epoch)",
            fontsize=6.9, fontweight="bold", color="#92400E", va="center")

    ortho_arr(ax, [(0.683, 0.495), (0.555, 0.495), (0.555, 0.562), (0.412, 0.562), (0.412, 0.848), (0.222, 0.848)],
              C_AMBER, lw=1.7)
    ax.text(0.312, 0.862, "合法动作与目标归属 (30 Hz)" if zh else "Authorized Action (30 Hz)",
            fontsize=7.4, fontweight="bold", color="#92400E", ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    # 5. BOTTOM-RIGHT: LEGEND
    lx, ly, lw_b, lh_b = 0.685, 0.065, 0.285, 0.215
    ax.add_patch(Rectangle((lx, ly), lw_b, lh_b, facecolor="#FFFFFF", edgecolor=C_DARK, linewidth=1.1, zorder=4))
    ax.text(lx + lw_b / 2, ly + lh_b - 0.015, "图例 (数据流与训练路径)" if zh else "Legend (Dataflow & Training)",
            ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_DARK, zorder=5)

    legend_items = (
        [(C_DARK, "-", "环境交互与 30 Hz 物理安全闭环"),
         (C_BLUE, "-", "残差 PPO Actor 推理与目标计算"),
         (C_BLUE, "--", "Actor 梯度反向传播 (更新 θ)"),
         (C_RED, "-", "残差 PPO Critic 估值与损失计算"),
         (C_RED, "--", "Critic 梯度反向传播 (更新 φ)"),
         (C_PURPLE, "-", "离线 VLM 多模态特征与质量门控"),
         (C_AMBER, "-", "RSAS 确定性权限裁决与动作授权")]
        if zh else
        [(C_DARK, "-", "Env interaction & 30 Hz safety loop"),
         (C_BLUE, "-", "Residual PPO Actor forward & loss"),
         (C_BLUE, "--", "Actor backpropagation (update θ)"),
         (C_RED, "-", "Residual PPO Critic value & loss"),
         (C_RED, "--", "Critic backpropagation (update φ)"),
         (C_PURPLE, "-", "Offline VLM fusion & quality gate"),
         (C_AMBER, "-", "RSAS deterministic authority flow")]
    )
    for idx, (col, ls, txt) in enumerate(legend_items):
        yy = ly + lh_b - 0.046 - idx * 0.025
        ax.plot([lx + 0.014, lx + 0.048], [yy, yy], color=col, linestyle=ls, linewidth=1.8, zorder=5)
        ax.text(lx + 0.056, yy, txt, ha="left", va="center", fontsize=7.1, color=C_DARK, zorder=5)

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        print("Saved:", p)
    plt.close(fig)


def main() -> None:
    draw_diagram("zh", [OUT_ZH, OUT_ARTIFACT])
    draw_diagram("en", [OUT_EN])


if __name__ == "__main__":
    main()
