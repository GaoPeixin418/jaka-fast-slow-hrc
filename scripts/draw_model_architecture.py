"""Draw a detailed, publication-grade Model Architecture Diagram showing exact
neural network layers, tensor dimensions, gating formulas, RSAS bridge, and
fast-control residual PPO + predictive safety shield pipeline.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PAPER = Path(r"D:\jaka_vla_paper\paper\figures_zh_final\fig_model_architecture_detail.png")
OUT_ARTIFACT = Path(r"C:\Users\GPX\.gemini\antigravity\brain\f962b432-1d9d-4322-9d89-efd629ffa082\model_architecture_detail.png")

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
})

C_DARK = "#0F172A"
C_TEXT = "#334155"
C_BLUE = "#2563EB"
C_BLUE_BG = "#EFF6FF"
C_TEAL = "#0D9488"
C_TEAL_BG = "#F0FDFA"
C_AMBER = "#D97706"
C_AMBER_BG = "#FFFBEB"
C_INDIGO = "#4F46E5"
C_INDIGO_BG = "#EEF2FF"
C_RED = "#DC2626"
C_RED_BG = "#FEF2F2"
C_PURPLE = "#7C3AED"
C_PURPLE_BG = "#F5F3FF"
C_SLATE = "#64748B"
C_GRAY_BG = "#F8FAFC"


def box(ax, x, y, w, h, title, lines, fc, ec, tc=C_DARK, ls="-", lw=1.3, tfs=8.4, bfs=7.3, align="center"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw
    )
    ax.add_patch(p)
    if not lines:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=tc)
    else:
        ax.text(x + w / 2, y + h - 0.014, title, ha="center", va="top",
                fontsize=tfs, fontweight="bold", color=tc)
        body = "\n".join(lines)
        tx = x + w / 2 if align == "center" else x + 0.010
        ax.text(tx, y + h - 0.040, body, ha=align, va="top",
                fontsize=bfs, color=C_TEXT, linespacing=1.32)


def arrow(ax, x1, y1, x2, y2, color=C_DARK, ls="-", lw=1.35, rad=0.0):
    style = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0"
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=11.5,
        color=color, linestyle=ls, linewidth=lw,
        connectionstyle=style
    )
    ax.add_patch(a)


def main() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 9.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        "传送带人机协作分拣系统模型架构与张量数据流图（慢系统神经网络 × RSAS 权限层 × 快系统残差 PPO 控制）",
        fontsize=12.5, fontweight="bold", y=0.985, color=C_DARK
    )

    # ==========================================================================
    # LAYER 1 (TOP): SLOW SEMANTIC MODEL (y: 0.56 .. 0.945)
    # ==========================================================================
    ax.add_patch(FancyBboxPatch((0.015, 0.56), 0.97, 0.385, boxstyle="round,pad=0.006,rounding_size=0.015",
                                facecolor="#FAFCFF", edgecolor=C_BLUE, linestyle="-", linewidth=1.3))
    ax.text(0.028, 0.935, "第一层：慢系统意图识别模型（输出 4 类动作概率：继续抓取 / 保守等待 / 委派给人 / 夹持搬运）",
            fontsize=9.2, fontweight="bold", color=C_BLUE, va="top")

    # Offline VLM+Fusion dashed sub-box inside Layer 1 (top half of Layer 1)
    ax.add_patch(FancyBboxPatch((0.025, 0.705), 0.95, 0.205, boxstyle="round,pad=0.005,rounding_size=0.012",
                                facecolor="#FFFFFF", edgecolor=C_SLATE, linestyle="--", linewidth=1.1))
    ax.text(0.036, 0.900, "离线多模态融合评测链路（240 段渲染片段 5 折交叉验证；独立双线程测速 8.28 Hz）",
            fontsize=8.0, fontweight="bold", color=C_SLATE, va="top")

    # Visual branch flow (left to right)
    box(ax, 0.035, 0.785, 0.125, 0.088, "视觉与指令输入",
        ["近 5 帧 RGB 图像", "+ 任务文本指令"], C_BLUE_BG, C_BLUE, C_BLUE, tfs=7.8, bfs=7.0)
    box(ax, 0.180, 0.785, 0.155, 0.088, "冻结 SmolVLM2-500M",
        ["单切片编码 (权重冻结)", "输出 5×960 维语义特征"], C_BLUE_BG, C_BLUE, C_BLUE, tfs=7.8, bfs=7.0)
    box(ax, 0.355, 0.785, 0.140, 0.088, "时序统计 + PCA",
        ["均值/一二阶差分/锚点", "折内 PCA 降至 20 维"], C_BLUE_BG, C_BLUE, C_BLUE, tfs=7.8, bfs=7.0)
    box(ax, 0.515, 0.785, 0.145, 0.088, "视觉分支语义头",
        ["3×MLP (20→48→4)", "+ 温度缩放 → p_v (4维)"], C_BLUE_BG, C_BLUE, C_BLUE, tfs=7.8, bfs=7.0)

    arrow(ax, 0.162, 0.829, 0.178, 0.829, C_BLUE)
    arrow(ax, 0.337, 0.829, 0.353, 0.829, C_BLUE)
    arrow(ax, 0.497, 0.829, 0.513, 0.829, C_BLUE)

    # Quality Gate row inside offline sub-box (y: 0.715..0.772)
    box(ax, 0.035, 0.714, 0.270, 0.056, "无真值在线信号健康度 (8 维)",
        ["视觉: 清晰度/亮度/遮挡/帧差 | 轨迹: 丢帧/抖动/跳变/停滞"],
        C_PURPLE_BG, C_PURPLE, C_PURPLE, tfs=7.6, bfs=6.7)
    box(ax, 0.335, 0.714, 0.240, 0.056, "质量门控 MLP (12→24→2)",
        ["8 维健康 + 两分支最大概率/熵 → r_v, r_k"],
        C_PURPLE_BG, C_PURPLE, C_PURPLE, tfs=7.6, bfs=6.7)
    box(ax, 0.695, 0.720, 0.265, 0.153, "可靠性自适应融合与拒判",
        ["• 动态权重 α = r_v / (r_v + r_k + ε)",
         "• 融合概率 p = α·p_v + (1-α)·p_k",
         "• 双退化门限: r_v, r_k < 0.30 触发拒判",
         "• (另设独立单帧 LoRA r=8 于 CF-80 评测)"],
        C_PURPLE_BG, C_PURPLE, "#5B21B6", tfs=8.0, bfs=7.0, align="left")

    arrow(ax, 0.307, 0.742, 0.333, 0.742, C_PURPLE)
    arrow(ax, 0.577, 0.742, 0.693, 0.765, C_PURPLE)
    arrow(ax, 0.662, 0.829, 0.693, 0.829, C_BLUE)

    # Online Closed-Loop Trajectory Branch (bottom half of Layer 1, y: 0.575..0.690)
    box(ax, 0.035, 0.580, 0.195, 0.105, "0.80 s 历史轨迹窗口",
        ["手距双球、接近速率、后撤量、",
         "路径直线性、归属与可接手标志",
         "→ 18 维因果轨迹特征"],
        C_TEAL_BG, C_TEAL, C_TEAL, tfs=8.0, bfs=7.0)

    box(ax, 0.265, 0.580, 0.235, 0.105, "闭环轨迹语义头 (3×MLP 集成)",
        ["LayerNorm(18) → Linear(18→32)+GELU",
         "→ Linear(32→4) + 温度缩放",
         "输出 4 类动作概率 p_k (标称/连续流闭环)"],
        C_TEAL_BG, C_TEAL, "#115E59", tfs=8.0, bfs=7.0)

    box(ax, 0.535, 0.580, 0.215, 0.105, "对数概率指数平滑",
        ["平滑系数 γ = 0.45 更新信念",
         "计算最高置信度 C 与",
         "归一化香农熵 H ∈ [0, 1]"],
        C_TEAL_BG, C_TEAL, "#115E59", tfs=8.0, bfs=7.0)

    box(ax, 0.780, 0.580, 0.190, 0.105, "单槽覆盖式非阻塞邮箱",
        ["始终覆盖保留最新帧观测",
         "打包提案元组 (a_raw, C, H,",
         "t_cap, target_id, epoch, dir_ver)"],
        C_GRAY_BG, C_SLATE, C_DARK, tfs=7.9, bfs=6.9)

    arrow(ax, 0.232, 0.632, 0.263, 0.632, C_TEAL)
    arrow(ax, 0.502, 0.632, 0.533, 0.632, C_TEAL)
    arrow(ax, 0.752, 0.632, 0.778, 0.632, C_TEAL)
    # Dashed compatibility arrow from offline fusion to log-prob smoothing
    arrow(ax, 0.760, 0.718, 0.660, 0.688, C_SLATE, ls="--", lw=1.1)
    # Trajectory branch also feeds offline fusion (3xMLP 18->48->4)
    arrow(ax, 0.415, 0.688, 0.710, 0.718, C_TEAL, ls="--", lw=1.0)
    ax.text(0.55, 0.697, "离线融合共用 18 维轨迹特征 (3×MLP 18→48→4)", fontsize=6.9, color=C_SLATE,
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    # ==========================================================================
    # LAYER 2 (MIDDLE): 30 Hz RSAS AUTHORITY SHIELD (y: 0.365 .. 0.525)
    # ==========================================================================
    ax.add_patch(FancyBboxPatch((0.015, 0.365), 0.97, 0.160, boxstyle="round,pad=0.006,rounding_size=0.015",
                                facecolor=C_AMBER_BG, edgecolor=C_AMBER, linestyle="-", linewidth=1.7))
    ax.text(0.028, 0.515, "第二层：30 Hz 可验证运行时语义权限盾（RSAS）—— 解耦异步语义建议与底层运动执行的确定性安全闸门",
            fontsize=9.2, fontweight="bold", color="#92400E", va="top")

    box(ax, 0.030, 0.380, 0.295, 0.108, "10 阶段所有权状态机",
        ["归属主体: robot / human / quarantine",
         "7 活动阶段 + 3 终态 (BFS 35态/482态零违例)",
         "抓后取消隔离: 松手且撤离 >0.14 m (3 s 报警)"],
        "#FFFFFF", C_AMBER, "#92400E", tfs=8.0, bfs=7.0, align="left")

    box(ax, 0.345, 0.380, 0.295, 0.108, "防竞态版本与代际核验",
        ["• 单调 epoch_id: 拦截 A→B→A 过期旧提案",
         "• directive_version: 禁委派全链路联动撤销",
         "• 同拍优先级: 物理抓持 > 指令撤销 > 旧邀约"],
        "#FFFFFF", C_AMBER, "#92400E", tfs=8.0, bfs=7.0, align="left")

    box(ax, 0.660, 0.380, 0.310, 0.108, "七级确定性裁决与超时回收",
        ["① 夹持必搬运 → ② 隔离/人方必等待 → ③ 冷重填",
         "④–⑥ 鲜活 ≤0.80 s / 可靠 ≥0.25 / 编号代际匹配",
         "⑦ C≥0.72, H≤0.62, 连续 2 帧确认 (2 s/4.5 s 回收)"],
        "#FFFFFF", C_AMBER, "#92400E", tfs=8.0, bfs=7.0, align="left")

    arrow(ax, 0.327, 0.434, 0.343, 0.434, C_AMBER)
    arrow(ax, 0.642, 0.434, 0.658, 0.434, C_AMBER)
    # Mailbox -> RSAS
    arrow(ax, 0.875, 0.578, 0.875, 0.527, C_AMBER, lw=1.8)
    ax.text(0.883, 0.552, "异步提案", fontsize=7.5, color="#92400E", fontweight="bold", va="center")

    # ==========================================================================
    # LAYER 3 (BOTTOM): 30 Hz FAST CONTROL MODEL (y: 0.03 .. 0.325)
    # ==========================================================================
    ax.add_patch(FancyBboxPatch((0.015, 0.03), 0.97, 0.295, boxstyle="round,pad=0.006,rounding_size=0.015",
                                facecolor="#F8FAFC", edgecolor=C_DARK, linestyle="-", linewidth=1.4))
    ax.text(0.028, 0.315, "第三层：30 Hz 快系统运动控制模型（实时直连人手位置/速度，不等待慢系统推理）",
            fontsize=9.2, fontweight="bold", color=C_DARK, va="top")

    # Top row in Layer 3: Nominal tracker (y: 0.195..0.280)
    box(ax, 0.030, 0.190, 0.215, 0.095, "四阶段标称前馈跟踪器",
        ["预抓取 / 下探 / 投放 / 归位",
         "传送带速度前馈 (0.25 s / 0.30 s)",
         "→ 笛卡尔基础位移 u_IK ∈ R³"],
        C_INDIGO_BG, C_INDIGO, "#3730A3", tfs=8.0, bfs=7.0)

    # Bottom row in Layer 3: Residual PPO neural network (y: 0.050..0.160)
    box(ax, 0.030, 0.050, 0.145, 0.108, "27 维几何状态",
        ["末端/目标相对位姿",
         "人机净空、人手速度",
         "0.45 s 预测与阶段码"],
        C_INDIGO_BG, C_INDIGO, "#3730A3", tfs=7.9, bfs=6.9)

    box(ax, 0.195, 0.050, 0.205, 0.108, "残差 PPO 策略网络 (Actor)",
        ["Linear(27→64) + Tanh",
         "Linear(64→64) + Tanh",
         "Linear(64→3) → a ∈ [-1,1]³ (<0.05 ms)"],
        C_INDIGO_BG, C_INDIGO, "#3730A3", tfs=7.9, bfs=6.9)

    # Action Fusion box
    box(ax, 0.428, 0.115, 0.175, 0.135, "有界残差叠加 [式 (3)]",
        ["u_cand = Clip_0.018(",
         "  u_IK + η_stage · β · a )",
         "β = 0.015 m (限幅 0.018 m)",
         "归位阶段 η_reset = 0"],
        "#FFFFFF", C_INDIGO, "#3730A3", tfs=7.9, bfs=6.9)

    # Predictive Safety Shield box
    box(ax, 0.625, 0.065, 0.175, 0.210, "0.85 s 预测主动外撤安全盾",
        ["沿人手速度推演多连杆胶囊",
         "• 预测 <0.205 m 或瞬时 <0.135 m",
         "  → 远离+向上外撤 (0.016 m)",
         "• 8 步滞回保持 (>0.245 m 解除)",
         "• <0.105 m 触发硬急停",
         "→ 安全位移 u_safe ∈ R³"],
        C_RED_BG, C_RED, "#991B1B", tfs=7.9, bfs=6.8, align="left")

    # DLS-IK & Joint Verification box
    box(ax, 0.822, 0.065, 0.150, 0.210, "阻尼 IK 与关节复核",
        ["• 肘部朝上姿态约束",
         "• 自碰排斥 (d_self≥0.035 m)",
         "• 下发前校验关节净空",
         "  与单步步长限幅",
         "→ 6 自由度关节目标",
         "  q_cmd (30 Hz / PD PhysX)"],
        C_TEAL_BG, C_TEAL, "#115E59", tfs=7.9, bfs=6.8, align="left")

    # Arrows inside Layer 3
    arrow(ax, 0.177, 0.104, 0.193, 0.104, C_INDIGO)
    arrow(ax, 0.247, 0.235, 0.426, 0.205, C_INDIGO)
    arrow(ax, 0.402, 0.110, 0.426, 0.155, C_INDIGO)
    arrow(ax, 0.605, 0.175, 0.623, 0.175, C_RED, lw=1.6)
    arrow(ax, 0.802, 0.175, 0.820, 0.175, C_TEAL, lw=1.6)

    # RSAS -> Fast Control
    arrow(ax, 0.140, 0.363, 0.140, 0.287, C_AMBER, lw=1.8)
    ax.text(0.152, 0.345, "合法语义动作与目标归属 (30 Hz)", fontsize=7.6, color="#92400E", fontweight="bold",
            va="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    # Direct Human Real-Time Sensor Feed to Fast Layer
    ax.text(0.712, 0.345, "实时三维人手位置/速度直连快层 (30 Hz)",
            fontsize=7.6, color=C_RED, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    arrow(ax, 0.712, 0.333, 0.712, 0.277, C_RED, lw=1.5)

    OUT_PAPER.parent.mkdir(parents=True, exist_ok=True)
    OUT_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PAPER, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_ARTIFACT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", OUT_PAPER)
    print("Saved:", OUT_ARTIFACT)


if __name__ == "__main__":
    main()
