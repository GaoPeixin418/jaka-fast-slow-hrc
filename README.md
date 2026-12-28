# Intent-Aware Fast–Slow Hierarchical Control for Human–Robot Collaborative Conveyor Sorting
### 面向传送带人机协作分拣的意图感知快慢协同控制

[![Simulator](https://img.shields.io/badge/Isaac%20Sim-6.0.1-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/isaac/sim)
[![VLM](https://img.shields.io/badge/Slow%20System-SmolVLM2--500M-1D4E89)](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
[![RL](https://img.shields.io/badge/Fast%20System-Residual%20PPO%20%2B%20IK-156B5B)](#)
[![Safety](https://img.shields.io/badge/Authority-RSAS%20Formal%20Verified-9A161D)](#)
[![Robot](https://img.shields.io/badge/Robot-JAKA%20ZU7-334155)](#)

---

## 1. 项目简介 | Overview

在共享传送带人机协作分拣场景中，传统机器人避障方法仅将人手视为动态障碍物（“只躲不让”），当操作员与机械臂同时伸向移动目标时，容易产生反复退让与争抢；而直接用视觉语言模型（VLM）端到端输出控制动作，又面临百毫秒级推理延迟、异步指令乱序以及缺乏底层物理安全保障的矛盾。

本项目针对 **JAKA ZU7 六轴协作机械臂** 与 **移动传送带人机协作分拣工位**（基于 **NVIDIA Isaac Sim 6.0.1** 构建拟人前臂手掌与未见工具干扰场景），提出并实现了一套**意图感知三模块快慢协同控制框架**：

1. **慢系统（Slow System, ~2 Hz 异步）**：融合 **17 维随传送带移动目标参考系轨迹意图网络**（完全去除仿真特权特征）与 **权重冻结 `SmolVLM2-500M` 轻量视觉语言头**（配合手部局部 ROI 裁剪），通过基于视觉置信度的概率修正抑制“手持工具路过”或“口头禁止委派”下的误委派。
2. **运行时语义权限层（RSAS, 30 Hz）**：将高层语义建议与底层执行授权解耦，通过**十阶段所有权状态机**、**目标代次编号 (`epoch_id`)**、**指令版本管理 (`directive_version`)**、连续两帧确认与抓后取消 `0.14 m` 异常隔离，杜绝异步跨代指令竞态与争抢。
3. **快系统（Fast System, 30 Hz 独立实时控制）**：`0.35 s` 传送带前视标称 IK 追踪 + **有界三维残差 PPO**（`±0.015 m`）+ **`0.85 s` 预测主动外撤安全滤波器**（`<0.205 m` 平滑外撤、`>0.245 m` 滞回恢复、`<0.105 m` 急停）+ 阻尼最小二乘 IK 自碰校验，永不被慢系统推理阻塞。

> **English Summary**: This repository implements an **Intent-Aware Fast–Slow Hierarchical Control** architecture for human–robot collaborative (HRC) sorting on a moving conveyor using a 6-DoF **JAKA ZU7** robot in **NVIDIA Isaac Sim 6.0.1**. It decouples low-frequency (~2 Hz) multimodal intent inference (moving-target-frame kinematic MLP + frozen `SmolVLM2-500M` lightweight vision-language head) from high-frequency (30 Hz) real-time motion control (lookahead IK + bounded 3D Residual PPO + 0.85 s predictive safety shield) via a formally verified **Runtime Semantic Authority Shield (RSAS)**.

---

## 2. 仿真场景与系统架构 | Simulation & Architecture

### 2.1 Isaac Sim 6.0.1 拟人手与未见工具防过拟合协作工位
![Isaac Sim 3D Workstation Storyboard](paper/figures/fig_story1_workstation_4frames.png)

### 2.2 仿真演示视频 | Isaac Sim 6.0.1 Showcase Videos

- 🎬 **完整 7 场景合集演示（推荐观看）**：[00_FULL_HRC_7Scenarios_Showcase.mp4](demos/isaac_6scenarios_showcase/videos/00_FULL_HRC_7Scenarios_Showcase.mp4)（15.0 MB）

| 场景编号 | 演示内容 | 视频链接 |
|---|---|---|
| 场景 01 | 去慢系统（仅快控）：人手伸手时反复退让与争抢对比 | [01_fast_only_compete.mp4](demos/isaac_6scenarios_showcase/videos/01_fast_only_compete.mp4) |
| 场景 02 | 完整系统：主动委派与人机平滑交接 | [02_active_delegation_handover.mp4](demos/isaac_6scenarios_showcase/videos/02_active_delegation_handover.mp4) |
| 场景 03 | 人手犹豫徘徊与横穿作业通道时的平滑避让 | [03_hesitate_and_crossing.mp4](demos/isaac_6scenarios_showcase/videos/03_hesitate_and_crossing.mp4) |
| 场景 04 | 高速突刺逼近与 `0.85 s` 预测主动外撤安全盾 | [04_highspeed_lunge_retreat.mp4](demos/isaac_6scenarios_showcase/videos/04_highspeed_lunge_retreat.mp4) |
| 场景 05 | RSAS 抓后突发取消隔离（`0.14 m` 安全撤离恢复） | [05_rsas_post_grasp_quarantine.mp4](demos/isaac_6scenarios_showcase/videos/05_rsas_post_grasp_quarantine.mp4) |
| 场景 06 | 手持工具经过与口头禁止委派下的误委派抑制 | [06_tool_busy_and_prohibit.mp4](demos/isaac_6scenarios_showcase/videos/06_tool_busy_and_prohibit.mp4) |
| 场景 07 | 随机间隔传送带连续流人机协作分拣 | [07_random_conveyor_stream.mp4](demos/isaac_6scenarios_showcase/videos/07_random_conveyor_stream.mp4) |

### 2.3 三模块快慢协同系统总体架构与网络原理
![System Architecture and Network Schematic](paper/figures/fig_embodied2_net_arch.png)

### 2.4 RSAS 十阶段所有权状态机与对抗协议消融
![RSAS Ownership Automaton and Adversarial Replay](paper/figures/fig_r2_3_rsas_fsm_and_tiers.png)

---

## 3. 核心实验结果 | Key Benchmark Results

### 3.1 统一 120 局闭环对比（9 种方法 × 120 局 = 1,080 局，全组 0 碰撞）
![Unified 120-Episode Closed-Loop Results](paper/figures/fig_embodied3_main_results.png)

| 方法配置 | 无差错成功率 (%) | 误委派 (FP) | 越权拍数 | 硬干预 (步/局 ↓) | 末端加加速度 (m/s³ ↓) | 碰撞数 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **完整系统（本文）** | **91.7%** | **10** | **0** | **57.5** | **65.5** | **0** |
| 去慢系统（仅快控） | 100.0%* | 0 | 0 | 89.9 (+56.3%) | 90.0 (+37.4%) | 0 |
| 去视觉分支（V1 轨迹+文本） | 83.3% | 22 (`p_Holm=0.0117`) | 0 | 57.8 | 66.1 | 0 |
| 去 RSAS 权限层 | 0.0% | 84 | 4,325 | 65.3 | 66.7 | 0 |
| 去残差 PPO（纯 IK） | 91.7% | 10 | 0 | 71.8 (`p_Holm≤0.0012`) | 83.5 | 0 |
| 低通滤波 IK | 91.7% | 10 | 0 | 74.6 (`p_Holm≤0.0012`) | 71.1 | 0 |
| 传统规则法 | 45.8% | 104 | 0 | 48.4 | 67.4 | 0 |
| CBF-QP（0.08 m 紧裕度） | 83.3% (20 争抢) | — | — | 19.3 | 54.0 | 0 |
| CBF-QP（0.18 m 匹配裕度） | 95.0% (2 争抢) | — | — | 100.5 | 43.1 | 0 |
| 纯端到端 BC / PPO | 0 / 60 | — | — | — | — | — |

*\*注：去慢系统完全不做委派故无误委派（FP=0），但面对人手伸手时完全依赖底层安全盾硬退让，导致硬干预与末端加加速度大幅上升。24 局实时 RTX 5070 `SmolVLM2-500M`（单帧 146–222 ms）锚定复现与上述闭环结果一致。*

### 3.2 其他关键实证汇总
- **40 帧未见绿色卡尺 & 桌面干扰物留出视觉消融**：`V0 仅轨迹 50.0%` → `V1 +文本 70.0%` → `V2 +全图视觉 80.0%` → `V3 全图多模态 85.0% (纯视觉 F1 0.759)` → `V3-ROI 手部裁剪多模态 85.0% (纯视觉 F1 0.800, 桌面干扰 12/12, 未见工具 6/12, vs V1 McNemar p=0.03125)`。
- **RSAS 形式化验证与故障注入**：有限离散模型穷举 BFS（单目标 35 态 / 156 转移；双目标 482 态 / 1,858 转移）5 项安全性质 **0 违例**；10,000 条异步故障注入序列（150,399 次乱序/延迟/重复故障）**0 违例**；120 局对抗重放误放行 **0/120**（去门控 `120/120`）。
- **12 场景开启重力纯关节 PD PhysX 闭环**：**12/12** 全部完成、**0 碰撞**、末端追踪中位误差 **1.6 mm**（2/12 极端工况下短时低于 `0.080 m` 净空门限 `33.3–100.0 ms`）。

---

## 4. 仓库目录结构 | Repository Structure

```text
.
├── configs/                 # 统一环境、安全层、快慢系统参数配置 (paper_base.yaml)
├── src/paper_hrc/           # 核心算法模块
│   ├── intent_slow_system.py         # 慢系统：移动目标参考系轨迹特征 + 视觉概率修正
│   ├── semantic_authority_shield.py  # RSAS 运行时语义权限层（十阶段状态机/代次/版本门控）
│   ├── safety_shield.py              # 0.85 s 预测主动外撤安全滤波器与自碰校验
│   ├── residual_rl_env.py            # 有界三维残差 PPO 训练环境
│   ├── fast_actor_np.py              # 轻量化残差策略推理封装
│   ├── kinematics.py                 # JAKA ZU7 运动学与阻尼最小二乘 IK
│   ├── articulated_human_usd.py      # Isaac Sim 多关节拟人前臂与五指手掌模型构建
│   └── paper_closed_loop_v2.py       # 统一异步闭环仿真评测框架
├── models/                  # 已训练并锁定的轻量权重（轨迹 MLP、SmolVLM2 分类头、残差 PPO，共 ~5 MB）
├── scripts/                 # 训练、形式化验证、闭环消融、纯 PD 仿真、交互演示与绘图脚本
├── viewer/                  # 离线交互式 HTML 可视化复核面板
├── paper/figures/           # 论文与架构高清配图
├── docs/                    # 项目设计蓝图与实验记录
├── 启动IsaacSim真实动力学交互演示.bat   # 一键启动 Isaac Sim 6.0.1 键鼠实时人机协作 Demo
└── 启动键鼠交互演示.bat                # 轻量 Web HUD 键鼠交互演示入口
```

---

## 5. 快速上手 | Quick Start

### 5.1 运行环境参考
- **仿真器**：NVIDIA Isaac Sim 6.0.1（推荐 RTX GPU）
- **Python 依赖**：`numpy`, `torch`, `transformers`, `scipy`, `matplotlib`, `pyyaml`, `pillow`
- **VLM 底座**：`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`（冻结主干，仅加载 `models/smolvlm2_roi_visual_gate_v4.npz` 轻量分类头）

### 5.2 常用运行指令

```bash
# 1. 运行 RSAS 有限状态机穷举 BFS 验证与 10,000 条异步故障注入
python scripts/06a_verify_semantic_authority_shield.py

# 2. 运行统一 120 局闭环消融与外部基线评测（9 种配置 × 120 局）
python scripts/18b_expanded_closedloop_and_stats.py

# 3. 启动轻量键鼠实时人机协作交互演示（浏览器打开 http://127.0.0.1:8765）
python scripts/10_interactive_hrc_demo.py

# 4. 启动 NVIDIA Isaac Sim 6.0.1 真实动力学纯 PD 键鼠实时协作 Demo
D:\isaacsim\python.bat scripts/11_isaac_interactive_pd_demo.py
```

---

## 6. 当前客观边界与后续规划 | Limitations & Roadmap

- **手部 ROI 定位边界**：当前手部局部裁剪框由仿真三维位置投影辅助定位；后续将接入 RGB-D 相机与独立视觉手部检测器（如 MediaPipe / YOLO）实现完全端到端视觉感知。
- **主动委派召回保守**：慢系统当前核心增益体现在抑制误委派（FP `22→10`）与降低安全硬干预/加加速度，对主动委派仍偏保守（`FN=20`）；未见工具单帧识别率为 `6/12`，后续将扩充多样化工具样本。
- **真机迁移**：下一步将在实验室实体 **JAKA ZU7** 协作臂与真实传送带工位开展真人手部随机协作与柔顺力控抓取验证。
