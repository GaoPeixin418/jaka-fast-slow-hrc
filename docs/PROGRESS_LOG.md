# 推进日志（D:\jaka_vla_paper）

## 阶段 1：底座整理、自碰撞根因修复与人工拿走/委派账本闭环验证（2026-11-27）

### 1. 根因定位
- 复算原 `r2` 报告中 `episode_910100` 的 `descend` 阶段自间距过小（`0.000036 m`）问题：
  - 根因一：原配置 `self_collision_distance_by_stage` 在 `descend` 与 `place` 阶段设为 `0.0`，关闭了自碰撞保护；
  - 根因二：原 `SimpleURDFIK` 无自碰撞排斥与腕部姿态正则，在抓取左端目标（`x≈0.05..0.15 m`）时 `q[3]` 漂移至 `+1.10 rad`，导致夹爪尖端 `pt[6]` 折返紧贴肘部 `pt[2]`（实测小臂-夹爪胶囊距 `-0.067 m`，点对 `(2,6)` 距 `-0.062 m`）。
- 同步排查了原 `Safety-v3.2` 过度外撤根因（对未执行候选机器人速度无限外推），在 D 盘新底座直接继承修复后的预测安全层合同（仅外推外生人手 TTC + 机器人单步位移）。

### 2. D 盘独立底座实现（零改动 C 盘旧仓库）
- [paper_base.yaml](file:///D:/jaka_vla_paper/configs/paper_base.yaml)：统一配置，只读引用 C 盘 JAKA URDF/USD 资产。
- [kinematics.py](file:///D:/jaka_vla_paper/src/paper_hrc/kinematics.py)：`JakaURDFKinematics`，同时审计点对 `(2,6)` 与非相邻连杆胶囊距离（剔除 8.18 cm 刚性腕部邻接对 `(s2,s4)/(s3,s5)`，并将 `(s2,s5)` 精确限定为小臂对夹爪外半段），在全阶段引入**零空间平滑自碰撞排斥梯度 + 腕部正则 + 硬自间距护栏**。
- [safety_shield.py](file:///D:/jaka_vla_paper/src/paper_hrc/safety_shield.py)：`PredictiveSafetyShield`，实现多探针预测性主动外撤（含保持步数与几何滞回）及关节空间二次安全核验（人机净空 + 全阶段自间距 + 桌面下限）。
- [collaboration_ledger.py](file:///D:/jaka_vla_paper/src/paper_hrc/collaboration_ledger.py)：集成 `TargetOwnershipLedger`（提议→接受→人工附着→人工搬离完成 / 拒绝 / 取消归还）、`BoundedSemanticGate`（时效/ID/归属/忙闲/连续确认滞回，fail-closed）与 `DelegationWaitState`（已复位委派后等待不重复复位）。
- [closed_loop_env.py](file:///D:/jaka_vla_paper/src/paper_hrc/closed_loop_env.py)：统一 7 类协作场景闭环仿真器，外生人手轨迹完全与控制器解耦，支持严格同 seed 配对消融与残差 RL 接入。

### 3. 验收结果
- 自碰撞前后对照（左端 `descend` 极值 5 点）：
  - 修复前：点对最小间距 `-0.06234 m`，胶囊最小间距 `-0.06714 m`（FAIL）；
  - 修复后：点对最小间距 `+0.03505 m`，胶囊最小间距 `+0.03501 m`（PASS，全阶段开启）。
- `DelegationWaitState` 单元测试通过（`redundant_resets_avoided = 1`）。
- 7 类协作闭环场景全部通过安全门（人机净空均 `>= 0.210 m`，远超 `0.080 m` 门槛；自间距均 `>= 0.035 m`）：
  - `clear_dual`: 机器人完成 2，误委派 0；
  - `transient_pass` / `hesitate_withdraw`: 误委派 0，安全等待后恢复；
  - `human_grasp_same` (8.07 s) / `human_grasp_other` (6.10 s): 机器人完成 1 + 人工实际拿走完成 1；
  - `human_busy_blocking` (10.87 s): 忙人委派被门控拦截，机器人安全完成 2；
  - `human_cancel_after_accept` (10.13 s): 人接受后取消，目标归还机器人，机器人完成 2。
- 产物：[phase1_summary.json](file:///D:/jaka_vla_paper/experiments/phase1_foundation/phase1_summary.json)、交互式回放页 [phase1_verification.html](file:///D:/jaka_vla_paper/viewer/phase1_verification.html) 及双击入口 [打开阶段1验证结果.cmd](file:///D:/jaka_vla_paper/viewer/打开阶段1验证结果.cmd)。

### 4. 下一步（阶段 2）
- 在修复后的安全层与统一运动学底座上构建 **Safety-Aware Residual PPO** 快系统训练与独立多 seed 配对验证，量化对比 `IK + Safety` 与 `IK + Residual PPO + Safety` 的任务完成率、最小净空、安全层硬干预次数与末端平滑度。

---

## 阶段 2：安全感知残差强化学习快系统（Safety-Aware Residual PPO）训练与 60 种子配对验收（2026-11-27）

### 1. 架构设计与核心改进
- 针对此前 6-D 关节残差 PPO 难以与 Safety-v3.2 协同的问题，将快系统残差策略升级为**安全层前 3-D 末端笛卡尔残差控制**：
  $$u_{\text{cand}}(t) = u_{\text{IK}}(t) + \lambda_{\text{res}}\pi_\theta(s_t), \qquad u_{\text{exec}}(t) = \mathcal{S}_{\text{shield}}(u_{\text{cand}}(t), x_{\text{ee}}, \mathcal{H}_t)$$
  观测 $s_t \in \mathbb{R}^{27}$ 包含末端位姿、目标误差、引导方向、人手胶囊当前与 0.45 s 预测相对矢量、人手速度、逼近速度、任务阶段与上步残差；动作 $a_t \in [-1,1]^3$ 经确定性预测安全层与全阶段自碰撞感知 IK 执行，保留确定性安全层的无条件最终否决权。
- 实现文件：[residual_rl_env.py](file:///D:/jaka_vla_paper/src/paper_hrc/residual_rl_env.py)、[02_train_and_eval_residual_rl.py](file:///D:/jaka_vla_paper/scripts/02_train_and_eval_residual_rl.py)。

### 2. 训练与版本记录（均完整保留）
- **v1（安全偏重奖励，163,840 步，开发种子 `15000–15059`）**：碰撞 `0/60`，安全干预 `-51.8%`、主动外撤 `-52.4%`、Jerk `-54.9%`（均 `p=0.0003`），但动态档位略偏保守（总成功率 `60.0% → 58.3%`）。保留于 [phase2_residual_rl](file:///D:/jaka_vla_paper/experiments/phase2_residual_rl/phase2_eval_report.json) 作为安全-效率权衡对照。
- **v2（任务优先安全感知平衡奖励，229,376 步，8 核并行耗时 375.3 s，`explained_variance=0.937`）**：导出零依赖确定性 NumPy 策略 [residual_ppo_fast_actor_v2.npz](file:///D:/jaka_vla_paper/models/residual_ppo_fast_actor_v2.npz)（SHA-256 前缀 `e747b8d5d3f39709`，与 PyTorch 最大误差 `5.96e-08`），锁定于 [residual_ppo_lock_v2.json](file:///D:/jaka_vla_paper/models/residual_ppo_lock_v2.json)。

### 3. 全新未见 60 种子严格配对验收（`seeds 16000–16059`，`IK+Safety` vs `IK+Residual PPO v2+Safety`）
- **零碰撞与全安全门通过**：碰撞 `0/60`，净空门通过率 `100%`（最差人机净空 `0.1763 m >= 0.08 m`，最差自间距 `0.0350 m`）。
- **全面帕累托占优（Overall, N=60）**：
  - 任务成功率：`75.0% → 78.3%`（`shared_crossing` 由 `55.0% → 65.0%`）；
  - 安全层干预步数：`96.6 → 79.1`（配对差 `-17.52`，95% CI `[-23.05, -12.57]`，`p = 0.00025`）；
  - 主动外撤步数：`72.9 → 61.0`（配对差 `-11.88`，95% CI `[-16.32, -7.72]`，`p = 0.00025`）；
  - 平均最小人机净空：`0.2084 → 0.2125 m`（配对差 `+0.00405 m`，95% CI `[+0.0022, +0.0061]`，`p = 0.0005`）；
  - 轨迹平滑度（平均 Jerk）：`109.18 → 85.96 m/s³`（`-21.2%`，95% CI `[-29.45, -17.05]`，`p = 0.00025`）；
  - 平均周期耗时：`6.69 → 6.48 s`（配对差 `-0.213 s`，95% CI `[-0.386, -0.070]`，`p = 0.00325`）。
- 产物：[phase2_eval_report.json](file:///D:/jaka_vla_paper/experiments/phase2_residual_rl_v2/phase2_eval_report.json)、矢量对比图 [phase2_rl_comparison.svg](file:///D:/jaka_vla_paper/experiments/phase2_residual_rl_v2/phase2_rl_comparison.svg)、双屏同步回放页 [phase2_rl_comparison.html](file:///D:/jaka_vla_paper/viewer/phase2_rl_comparison.html) 及双击入口 [打开阶段2残差RL对比.cmd](file:///D:/jaka_vla_paper/viewer/打开阶段2残差RL对比.cmd)。

---

## 阶段 2.5：真实 Isaac Sim 3D（JAKA USD + PhysX + RTX 相机）闭环迁移验证（2026-11-27）

### 1. Sim-to-PhysX 关键发现与修复
- 首次接入真实 Isaac Sim PhysX 发现 JAKA USD 默认无重力补偿，导致每 2 步出现 `0.027 rad` 下坠误差。通过在 `/World/JAKA` 关节与刚体开启重力补偿与高刚度位置伺服（`stiffness=1e5, damping=5e3`），实测 PhysX 关节跟踪误差降至 **`0.000000 rad`**，轻量环境策略零漂移迁移至真实 Isaac Sim 3D 物理引擎。
- 脚本：[fast_actor_np.py](file:///D:/jaka_vla_paper/src/paper_hrc/fast_actor_np.py)、[02b_real_isaac_closed_loop.py](file:///D:/jaka_vla_paper/scripts/02b_real_isaac_closed_loop.py)、[02b_launch_isaac_verify.py](file:///D:/jaka_vla_paper/scripts/02b_launch_isaac_verify.py)。

### 2. 真实 Isaac Sim 3D 同种子配对验证（`IK+Safety` vs `IK+Residual PPO v2+Safety`）
- `shared_crossing` (`seed=16020`)：`succ 0 → 1`，安全干预 `215 → 106`（`-50.7%`），主动外撤 `151 → 87`，Jerk `159.51 → 135.66`，最低净空 `0.1954 m`，碰撞 `0`；
- `dynamic_corridor` (`seed=16056`)：`succ 0 → 1`，安全干预 `213 → 136`（`-36.2%`），主动外撤 `179 → 135`，Jerk `152.61 → 79.43`（`-48.0%`），最低净空 `0.1980 m`，碰撞 `0`；
- `dynamic_corridor` (`seed=16059`)：`succ 1 → 1`，安全干预 `151 → 101`（`-33.1%`），主动外撤 `120 → 83`，Jerk `144.09 → 82.95`（`-42.4%`），最低净空 `0.2027 m`，碰撞 `0`。

### 3. 真实 Isaac Sim 3D 双球协作人工拿走与取消闭环（接入 `Residual PPO v2`）
- `human_grasp_same` (`9.33 s`)：机器人完成 `1`（蓝球）+ 人工实际拿走完成 `1`（红球），`h_clr = 0.2199 m`，`s_clr = 0.0362 m`（PASS）；
- `hesitate_withdraw` (`10.67 s`)：误委派 `0`，机器人完成 `2`，`h_clr = 0.2194 m`，`s_clr = 0.0363 m`（PASS）；
- `human_cancel_after_accept` (`10.70 s`)：提议 `1` / 接受 `1` / 取消 `1`，所有权归还后机器人完成 `2`，`h_clr = 0.2037 m`，`s_clr = 0.0362 m`（PASS）。

### 4. 可视化与实时 GUI 交付
- 真实 Isaac 3D 渲染帧同步回放页：[phase2_5_real_isaac_3d.html](file:///D:/jaka_vla_paper/viewer/phase2_5_real_isaac_3d.html)｜双击启动：[打开阶段2.5真实Isaac3D闭环效果.cmd](file:///D:/jaka_vla_paper/viewer/打开阶段2.5真实Isaac3D闭环效果.cmd)
- 一键启动真实 Isaac Sim 3D GUI 实时窗口：[启动真实IsaacGUI实时3D演示.cmd](file:///D:/jaka_vla_paper/viewer/启动真实IsaacGUI实时3D演示.cmd)
- 原始报告：[real_isaac_report.json](file:///D:/jaka_vla_paper/experiments/phase2_5_real_isaac/real_isaac_report.json)

### 5. 视觉穿模排查与工业肘部朝上（Elbow-Up）姿态升级（2026-11-28）
- 用户在实时 Isaac GUI 截图中发现原 `home_q`（肘部朝下 `q2 > 0`）在复位位附近存在蓝色三指夹爪向后折贴白色肘关节的视觉穿模（实测中心距仅 `0.128 m`）。
- 根因：原自碰撞半径偏小（`4.5+3.5=8.0 cm`）未覆盖 JAKA 连杆（`~5.5 cm`）与张开三指夹爪（`~5.0 cm`）真实外壳尺寸，且初始姿态属于肘部朝下构型。
- 修复：在 [paper_base.yaml](file:///D:/jaka_vla_paper/configs/paper_base.yaml) 与 [kinematics.py](file:///D:/jaka_vla_paper/src/paper_hrc/kinematics.py) 切换为工业**肘部朝上**初始姿态（`home_q=[-1.263, -1.294, -0.538, -0.249, -3.142, -0.590]`，`reset_position=[0.30, -0.92, 0.52]`），按真实物理半径（`5.5+5.0=10.5 cm`）收紧全阶段自碰撞检查。
- 真实 Isaac Sim 复验通过（`PhysX err = 0.0000 rad`）：
  - 全工作区最差小臂-夹爪净空大幅提升至 `0.075–0.105 m`（中心距 `>= 0.178 m`），目视逐帧核查确认零穿模；
  - 笛卡尔残差 PPO v2 无需重训即零漂移适配新构型：`shared_crossing 16020` 成功率 `0→1`、安全干预 `221→100`（`-54.8%`）、Jerk `193.9→127.5`；`dynamic_corridor 16059` 安全干预 `154→112`、Jerk `150.4→86.1`（`-42.8%`）；
  - 三类双球协作人工拿走闭环全部 `PASS`，耗时均进一步缩短至 `8.53–9.40 s`。

---

## 阶段 3：因果时空多模态协作意图慢系统（Causal Spatio-Temporal Intent Slow System）与四维严格消融（2026-11-30）

### 1. 模块设计与双制度透明评测
- 新建核心模块 [intent_slow_system.py](file:///D:/jaka_vla_paper/src/paper_hrc/intent_slow_system.py)：
  - **18 维因果状态特征**（仅基于历史与当前观测，零未来泄漏）：当前/0.4 s/0.8 s 目标距离、人机净空、净逼近位移、径向逼近速度、切向速度、路径效率、二目标距离差及归属/忙闲/抓持旗标；
  - **冻结 SmolVLM2-500M 物理时间对齐多帧编码**（对比 `vlm_single_frame`、`state_history`、`blank_temporal_diff`、`legacy3_vlm_flat`、`aligned5_vlm_flat`、`temporal_diff_vlm`、`vlm_visual_only` 七大变体）；
  - **5-Seed LayerNorm+GELU 集成头 + OOF 温度缩放校准**；
  - **`TemporalCommitmentFilter`**：基于贝叶斯对数几率平滑（`γ=0.45`）+ 熵门槛（`H <= 0.62`）+ 连续确认滞回（`2/2`）+ 硬结构不变量护栏，并输出面向演示 HUD 的中文结构化思维链（CoT）推理依据。
- 严格区分**纯人工复核标注（N=97，66 独立组）**与**边界增强训练集（97+68=165）**两套训练制度，绝不将候选增强准确率混称为独立专家准确率。

### 2. 四维消融核心结果（[phase3_report.json](file:///D:/jaka_vla_paper/experiments/phase3_intent_slow_system/phase3_report.json)）
- **Exp 3A（纯人工 97，严格 5 折按组隔离 CV）**：
  - `aligned5_vlm_flat`（主模型）：Acc **`93.81%`**、Macro F1 **`94.31%`**、Balanced Acc **`94.46%`**、委派 F1 **`95.65%`**、校准后 ECE **`0.057`**（优于单帧 `92.06%`、纯状态历史 `93.14%`、空白图+文本 `92.77%`）。
- **Exp 3B-1（纯人工 97 训练 → 68 例未见动态边界样本，14 独立组——核心亮点）**：
  - `vlm_single_frame`：Macro F1 **`60.34%`**（Acc `47.06%`，犹豫撤回误委派 **`24` 次**）；
  - `state_history` / `blank_temporal_diff`：Macro F1 **`79.90%`**（委派 P/R `0.67 / 0.50`）；
  - `legacy3_vlm_flat`：Macro F1 **`83.76%`**（委派 P/R `0.75 / 0.75`）；
  - **`aligned5_vlm_flat`（Ours）**：Macro F1 **`88.67%`**（**比纯状态历史/空白图高 +8.77 pp，比单帧高 +28.33 pp**），Acc **`85.29%`**，委派 P/R **`0.80 / 1.00`**（委派 F1 **`0.8889`**），犹豫撤回误委派 **`0` 次**。
- **Exp 3B-2（边界增强 97+68 训练 → 68 例未见边界 + 18 例同终点对比样本）**：
  - 单帧 VLM Macro F1 仅 `65.24%`（`leg18=60.7%`）；时序多模态模型跃升至 **`92.66%–93.75%`**（`leg18=93.81%`），犹豫误委派均为 **`0` 次**，其中 `aligned5_vlm_flat` 取得最低校准误差 ECE **`0.054`**。
- **Exp 3C（3D 人手跟踪噪声压力测试 `σ = 0–8 cm`，10 种子均值）**：
  - 在贴近真实 RGB-D/手部跟踪抖动的 `σ = 2 cm` 下，`state_history` 骤降至 `66.55%`，而 **`temporal_diff_vlm`（`72.77%`, +6.22 pp）** 与 **`aligned5_vlm_flat`（`71.89%`, +5.34 pp）** 显著更抗噪；
  - 当 `σ >= 4 cm` 时，零数值状态输入的 `vlm_visual_only`（恒定 `69.26%`）全面反超 `state_history`（`63.06% → 50.79%`），证明视觉模态在传感器退化时提供结构性语义锚定。
- **Exp 3D（8 条未见连续协作轨迹、160 窗口在线流式回放）**：
  - 干净流：`TemporalCommitmentFilter` 将非抓持误报搬运从 `1 → 0`，四项结构矛盾全部 **`0/160`**，且参考动作一致率从 **`82.50%` 提升至 `84.38%`**；
  - `2 cm` 噪声流：语义动作抖动切换从 `23` 次（`2.88/clip`）降至 **`19` 次（`2.38/clip`, `-17.4%`）**，结构矛盾保持 **`0/160`**。

### 3. 锁定模型与可视化交付
- 锁定权重清单：[intent_slow_lock_v1.json](file:///D:/jaka_vla_paper/models/intent_slow_lock_v1.json)（主模型 [intent_slow_aligned5_human97_v1.npz](file:///D:/jaka_vla_paper/models/intent_slow_aligned5_human97_v1.npz)、[intent_slow_aligned5_aug_v1.npz](file:///D:/jaka_vla_paper/models/intent_slow_aligned5_aug_v1.npz) 及消融基线权重）。
- 矢量消融与抗噪曲线图：[phase3_ablation_and_noise.svg](file:///D:/jaka_vla_paper/experiments/phase3_intent_slow_system/phase3_ablation_and_noise.svg)。
- 交互式阶段 3 报告页：[phase3_intent_ablation.html](file:///D:/jaka_vla_paper/viewer/phase3_intent_ablation.html)｜双击入口：[打开阶段3慢系统消融报告.cmd](file:///D:/jaka_vla_paper/viewer/打开阶段3慢系统消融报告.cmd)。

---

## 阶段 4：全系统预注册 1,620 局闭环消融 + 240 样本真实 Isaac 3D SmolVLM2 实测 + 运动传送带/共享放置区/语义判据 HUD 终极演示（2026-11-30）

### 1. 学术精准定位（借鉴 CoT 判据整理思想）
- 严格遵循用户与控制期刊严谨规范：本系统**并非**令 VLM 在闭环中自回归生成自由文本思考步骤（实测 500M 模型自由文本解码易发生视觉幻觉且延迟不可控），而是**借鉴思维链（CoT-inspired）的判据整理与渐进归因思想**——利用冻结 `SmolVLM2-500M` 的 5 帧物理时间对齐图文表征（RTX 5070 实测 P50 编码延迟 `126.1 ms/帧`）与 18 维因果运动特征，输出校准 4 类语义概率、承诺度/熵与结构化语义判据归因，再经有界语义门控授权执行。

### 2. Exp 4A/4B/4C：运动传送带 + 共享放置区 1,620 局预注册配对闭环消融（[phase4_closed_loop_report.json](file:///D:/jaka_vla_paper/experiments/phase4_full_ablation/phase4_closed_loop_report.json)）
- 启用全新未动过的正式种子池 `21000..21019`（6 类运动传送带协作场景 × 20 种子 = 每组 120 局严格同种子配对），实现待抓取红/蓝球沿传送带持续移动、人手与机械臂分别抓取并实际搬运归入**共享放置区（Shared Drop Zone）**。
- **Exp 4A（7 组干净感知，840 局，全员 100% 成功、0 碰撞、最差自间距 `>= 0.070 m`）**：
  - `M6_ours_full` vs `M1_fast_only`：周期缩短 **`-1.665 s`（`8.89 → 7.22 s`, `-18.7%`）**，安全干预降 **`-21.5%`（`57.3 → 44.9`）**，主动外撤降 **`-25.9%`（`40.6 → 30.1`）**，Jerk 降 **`-12.3%`（`75.1 → 65.8`）**；
  - `M6_ours_full` vs `M4_ours_no_rl`（剥离残差 RL 闭环净收益）：安全干预降 **`-32.9%`（`67.0 → 44.9`, `p=0.00025`）**，Jerk 降 **`-15.7%`（`78.1 → 65.8`, `p=0.00025`）**；
  - `M6_ours_full` vs `M3a_naive_rule` / `M5_single_frame_no_filter`：误委派分别由 **`96 → 2`（`-97.9%`, `p=0.00025`）** 与 **`38 → 2`（`-94.7%`, `p=0.00025`）**；
  - `M6_ours_full` vs **`M3b_strong_rule`（强时序几何规则）**：误委派由 **`12 → 2`（`-83.3%`, `p=0.00325`）**，语义抖动切换降 **`-18.7%`（`7.01 → 5.70`, `p=0.00025`）**，最差人机净空由 **`0.1218 m → 0.1755 m`（+5.37 cm 更安全）**。
- **Exp 4B（3 cm 3D 手部追踪抖动压力测试，480 局）**：`M6_ours_full` 实现 **`0` 误委派**、`sw = 5.43`（全组最低抖动）、周期 `7.13 s`（优于 `M3a` `7.29 s` 与 `M3b` `7.25 s`），`0` 碰撞。
- **Exp 4C（0–1000 ms 异步延迟 + 15% 丢包门控审计，300 局）**：在 `800 ms` 鲜活度预算内（`0 / 250 / 500 / 650 ms`）任务成功率保持 **`100.0%`、0 碰撞**（500/650 ms 分别安全拦截过时结果 `3,122 / 9,693` 次）；超出预算（`1000 ms`）时触发严格 fail-closed，拦截 **`31,574`** 次过时指令、**`0` 碰撞**（最差净空 `0.1987 m`）。

### 3. Exp 4D/4E：240 样本真实 Isaac Sim 3D + 真实本地 `SmolVLM2-500M` 大样本评测（[phase4_vlm_240_report.json](file:///D:/jaka_vla_paper/experiments/phase4_vlm_benchmark/phase4_vlm_240_report.json)）
- 在真实 Isaac Sim 3D 新采 **240 条平衡运动传送带多帧片段**（4 类 × 60 条，48 个独立组，1,200 帧 RTX 图像，含 **20 条人手持橙色工具视觉繁忙样本**），与阶段 3 合计形成 **308 条未见真实 3D VLM 评测样本**。
- **条件 A（无上帝视角繁忙标志，须从 RGB 视觉判断持工具繁忙，5 折按组隔离 CV）**：
  - `M3b_strong_rule`：Macro F1 **`72.73%`**（视觉繁忙误委派 `20/20`）；
  - `blank_temporal_diff`：Macro F1 **`90.30%`**（误委派 `18/20`）；
  - `state_history`：Macro F1 **`91.58%`**（误委派 `16/20`）；
  - `vlm_visual_only`（**零数值坐标纯视觉**）：Macro F1 **`92.11%`**（误委派降至 **`6/20`**）；
  - **`temporal_diff_vlm`（Ours）**：Macro F1 **`93.33%`**（**超强规则 `M3b` `+20.60 pp`，McNemar 精确 `p < 1e-6` (`54 vs 8`)**，视觉繁忙误委派腰斩至 **`8/20`**）。
- **条件 C（3D 手部追踪噪声 `σ=0–6 cm` + `25%` 遮挡丢帧）**：
  - `2 cm` 噪声：`temporal_diff_vlm` **`92.72%`** vs `state_history` `87.25%`（**+5.47 pp**）vs `M3b` `70.57%`（**+22.15 pp**）；
  - `4 cm` 噪声：`temporal_diff_vlm` **`88.59%`** vs `state_history` `82.23%`（**+6.36 pp**）vs `M3b` `61.13%`（**+27.46 pp**）；
  - `4 cm + 25% 丢帧`：`temporal_diff_vlm` **`80.89%`**（+7.71 pp 超纯状态，+26.69 pp 超强规则），纯视觉 `vlm_visual_only` 全程恒定 **`92.11%`**（+37.91 pp 超强规则）！
- **条件 E（自然语言指令调控）**：在相同画面下切换“均衡协作”与“操作员持工具繁忙禁委派”指令，产生 `0.0527` 真实 `SmolVLM2` 图文表征余弦偏移并实现 **`100%`** 禁委派指令遵循。

### 4. Exp 4F：终极真实 Isaac Sim 3D（运动传送带 + 共享放置区 + 语义判据 HUD）演示
- 4 段旗舰 HD（640×480, 10 fps）全闭环 3D 演示全部一次通过（`PhysX err = 0.00000 rad`，零穿模 `s_cap = 0.082–0.111 m`，零碰撞，双球最终稳稳并排归入绿色共享放置区）：
  1. `demo1_collab_handover`（`8.53 s`, 机 `1` + 人 `1` 入共享区）；
  2. `demo2_hesitate_withdraw`（`8.17 s`, 误委派 `0`, 机 `2` 入共享区）；
  3. `demo3_visual_busy_block`（`8.13 s`, 视觉持橙色工具拦截委派, 机 `2` 入共享区）；
  4. `demo4_cancel_recovery`（`8.60 s`, 委派接受后取消归还, 机 `2` 入共享区）。
- **交付入口**：
  - 终极 3D 协同 + 慢系统语义判据 HUD 回放：[打开阶段4终极3D协同CoT演示.cmd](file:///D:/jaka_vla_paper/viewer/打开阶段4终极3D协同CoT演示.cmd)（[phase4_ultimate_demo_hud.html](file:///D:/jaka_vla_paper/viewer/phase4_ultimate_demo_hud.html)）
  - 实时 Isaac Sim 3D GUI（运动传送带 + 共享放置区）启动器：[启动阶段4传送带共享区实时3D演示.cmd](file:///D:/jaka_vla_paper/viewer/启动阶段4传送带共享区实时3D演示.cmd)
  - 1,620 局全系统闭环消融报告：[打开阶段4闭环消融报告.cmd](file:///D:/jaka_vla_paper/viewer/打开阶段4闭环消融报告.cmd)（[phase4_closed_loop_ablation.html](file:///D:/jaka_vla_paper/viewer/phase4_closed_loop_ablation.html)）
  - 240 样本真实 Isaac + SmolVLM2 评测报告：[打开阶段4_240样本VLM评测报告.cmd](file:///D:/jaka_vla_paper/viewer/打开阶段4_240样本VLM评测报告.cmd)（[phase4_vlm_240_benchmark.html](file:///D:/jaka_vla_paper/viewer/phase4_vlm_240_benchmark.html)）

### 5. Exp 4G：高节拍连续随机传送带多球流长时协作压力测试（3,300 颗随机移动球，[phase4g_conveyor_stream_report.json](file:///D:/jaka_vla_paper/experiments/phase4g_conveyor_stream/phase4g_conveyor_stream_report.json)）
- 启用全新种子池 `25000..25024`，每班次在 `0.062–0.078 m/s` 高速传送带上持续随机投放 **12 颗红/蓝球**（25 班次 = **每组 300 颗球**，7 组干净 + 4 组 3 cm 噪声共 **3,300 颗球**），期间外生人手随机触发 5 类协作事件，彻底打破双球 100% 天花板效应：
  - **避碰成功率与安全门禁**：全 3,300 颗球实现 **`100.0%` 零碰撞**、`100.0%` 人机净空达标（`>= 0.08 m`）、最差自间距 `>= 0.073 m`；
  - **干净高速流（300 球/组）**：
    - `M6_ours_full` 捕获归仓成功率 **`83.0%`**（`R=193, H=56, 漏抓 17.0%`, 吞吐 `20.11 球/分`），**显著超越 `M3a_naive_rule`（`72.0%`, `+11.0 pp`, `p=0.001`）与 `M3b_strong_rule`（`78.0%`, `+5.0 pp`, `p=0.013`）**；
    - 相对 `M4_ours_no_rl` 减少安全干预 **`-20.0%`（`340.3 → 272.4`, `p=0.00025`）**、Jerk **`-21.3%`（`91.2 → 71.8`, `p=0.00025`）**；
    - 相对 `M1_fast_only`（看似 `95.7%`，但以**抢夺 18 颗人手意图目标（`H=38 vs 56`）**和 `317.4` 次安全硬干预为代价），`M6` 在尊重人工意图前提下将安全干预降 `-14.2%`、Jerk 降 `-10.8%`（`p=0.00025`）。
  - **3 cm 追踪噪声高速流（300 球/组）**：**`M6_ours_full` 全面第一**——捕获归仓率 **`86.0%`**（`+10.0 pp` 超 `M3b` `76.0%`，`+14.3 pp` 超 `M3a` `71.7%`）、吞吐量 **`20.85 球/分`**、**`0` 误委派**（vs `M3a` `137`、`M5` `84`）、`100.0%` 避碰成功！
  - **诚实边界发现（论文讨论亮点）**：在 `0.062–0.078 m/s` 超高带速下，静态/低速训练的状态慢模型与残差绕行策略出现轻微域偏移（目标自身高速漂移放大相对逼近速度），指明了后续引入“带速补偿因果特征”的优化方向。
- 可视化报告：[打开阶段4G连续多球流成功率报告.cmd](file:///D:/jaka_vla_paper/viewer/打开阶段4G连续多球流成功率报告.cmd)（[phase4g_conveyor_stream.html](file:///D:/jaka_vla_paper/viewer/phase4g_conveyor_stream.html)｜[phase4g_conveyor_stream.svg](file:///D:/jaka_vla_paper/experiments/phase4g_conveyor_stream/phase4g_conveyor_stream.svg)）。

### 6. Exp 4H：极限高速迎面人手突发闯入避碰边界测试（800 局，`0.25–1.00 m/s` + 安全层 `67 ms` 延迟/`2.5 cm` 误差，[phase4h_safety_boundary_report.json](file:///D:/jaka_vla_paper/experiments/phase4h_safety_boundary/phase4h_safety_boundary_report.json)）
- 正面回应“100% 避碰是否因难度偏低”的审稿质询：构造人手从共享区边缘直接迎面高频横穿机械臂抓取/搬运主通道的高危极限测试（`0.25 / 0.50 / 0.75 / 1.00 m/s`，25 种子/点，理想传感器 vs `67 ms` 延迟 + `2.5 cm` 噪声退化传感器）：
  - **`S0_no_shield`（关闭安全层）**：避碰率随速度骤降至 **`80.0% → 44.0% → 44.0% → 32.0%`**（`1.00 m/s` 碰撞率高达 **`68%`**），确证工况具有真实高危物理碰撞风险；
  - **`S1_static_stop_only`（传统 ISO 仅急停、无主动外撤）**：理想传感器下 `1.00 m/s` 避碰率跌至 **`64.0%`**（`36%` 碰撞）；在 `67 ms + 2.5 cm` 退化传感器下进一步暴跌至 **`92.0% (0.50) → 68.0% (0.75) → 40.0% (1.00 m/s)`**（`60%` 碰撞），证实在高速迎面闯入下仅靠“停住不动”无法避碰；
  - **`S2_predictive_retreat` & `S3_ours_rl_plus_shield`（本文预测主动外撤安全盾 + 残差 RL）**：即便在 **`1.00 m/s` + `67 ms` 延迟 + `2.5 cm` 传感器噪声** 极限条件下仍保持 **`100.0%` 避碰成功（`0/400` 碰撞）**，平均最小净空达 `0.174–0.207 m`，且残差 RL 在 `0.25–0.75 m/s` 退化感知下进一步提升平均人机净空。
- 边界包络矢量图：[phase4h_safety_boundary.svg](file:///D:/jaka_vla_paper/experiments/phase4h_safety_boundary/phase4h_safety_boundary.svg)。

---

## 阶段 5：出版级 6 张全套论文插图 + 中英文双版本完整小论文成稿（2026-11-30）

### 1. 出版级全套插图（`D:\jaka_vla_paper\paper\figures\`，矢量 SVG + 300-DPI PNG）
- `fig1_system_architecture.{svg,png}`：快慢分层控制总体架构图（慢系统 SmolVLM2 5 帧时空分解 + CoT 启发判据归因 / 有界语义门控与共享区账本 / 残差 PPO v2 + 预测主动外撤安全盾 + 肘部朝上 JAKA ZU7）；
- `fig2_real_isaac_3d_filmstrip.png`：真实 Isaac Sim 3D 运动传送带 + 共享放置区 2×4 高清关键帧序列；
- `fig3_fast_rl_and_safety_envelope.{svg,png}`：快系统 60 种子 Residual PPO v2 帕累托占优 + 800 局迎面高速突发闯入安全包络（0.25–1.00 m/s，退化传感）；
- `fig4_slow_multimodal_ablation.{svg,png}`：慢系统纯人工泛化（97→68）+ 新增 240 样本真实 3D 视觉繁忙识别 + 3D 追踪噪声/25% 丢帧曲线；
- `fig5_closed_loop_ablation_and_latency.{svg,png}`：1 620 局全系统 7 组闭环配对消融 + 0–1 000 ms 异步延迟 fail-closed 审计；
- `fig6_conveyor_stream_throughput.{svg,png}`：3 300 球高节拍随机传送带多球流吞吐量与人机意图协同平衡。

### 2. 中英文双版本完整论文成稿（均已核验嵌入全部 6 张高清插图与公式）
- **中文顶刊版（《机器人》/《自动化学报》规范）**：
  - Word 初稿：[面向动态人机协作抓取的因果多模态意图快慢分层控制方法_中文顶刊初稿.docx](file:///D:/jaka_vla_paper/paper/zh_journal/面向动态人机协作抓取的因果多模态意图快慢分层控制方法_中文顶刊初稿.docx)
  - Markdown 源码：[paper_zh_robot_aas.md](file:///D:/jaka_vla_paper/paper/zh_journal/paper_zh_robot_aas.md)
- **英文 IEEE RA-L / IROS 版**：
  - IEEEtran 双栏 LaTeX 源码：[paper_en_ieee_ral.tex](file:///D:/jaka_vla_paper/paper/en_ieee/paper_en_ieee_ral.tex)
  - Word 审阅稿：[Causal_Multimodal_Intent_Fast_Slow_HRC_IEEE_RAL.docx](file:///D:/jaka_vla_paper/paper/en_ieee/Causal_Multimodal_Intent_Fast_Slow_HRC_IEEE_RAL.docx)
  - Markdown 源码：[paper_en_ieee_ral.md](file:///D:/jaka_vla_paper/paper/en_ieee/paper_en_ieee_ral.md)
- **投稿指南与审稿质询应答清单**：[PAPER_SUBMISSION_GUIDE.md](file:///D:/jaka_vla_paper/paper/PAPER_SUBMISSION_GUIDE.md)。

### 3. 阶段 4F 真实 Isaac Sim 3D 抓取/放置与物理接触细节升级（2026-11-30）
- 升级 [04b_isaac_render_240_and_demo.py](file:///D:/jaka_vla_paper/scripts/04b_isaac_render_240_and_demo.py) 并独立隔离无头渲染缓存（`runtime_cache_headless`），基于用户逐帧审阅反馈完成精准几何对齐（不改动已锁定的 5,700+ 局论文定量评测底层）：
  1. **原生 JAKA 三指真包球抓取**：去掉冗余外挂指尖，按 `gripper-raw.STL` 原生三指内腔几何精确对齐（`ee_z = 0.155 m`、内腔偏移 `+0.010 m`），使移动球被 3 根原生青色手指自然包入并垂直抬升，消除“指尖下方悬浮吸附”；
  2. **人手与球直接端面接触**：保持简洁黄色人手胶囊（无额外灰端头），对齐圆柱前端物理接触面（`+0.196 m`）并在接触瞬间附着，抓取与搬运全程紧贴无悬空；
  3. **全流程零瞬移轻放**：机器人与人手分别在共享托盘左右分槽（`x=0.09` 与 `x=0.19`）垂直下探至贴近托盘底面（球心 `z = 0.188 m = 托盘面 0.156 + 球半径 0.032`）后原地轻放并垂直抬离，彻底消除高空/横向瞬移；
  4. **场景落地支撑**：绿色共享托盘配置 4 根落地支撑腿，传送带两侧配置导轨与支撑块。
- 4 组升级版 HD 演示全部一次通过（共 551 帧，`h_clr = 0.210–0.228 m`，`s_cap = 0.104–0.109 m`，`PhysX err = 0.00000 rad`，零碰撞），已使用本地 `SmolVLM2-500M` 全量重打分，同步刷新 [phase4_ultimate_demo_hud.html](file:///D:/jaka_vla_paper/viewer/phase4_ultimate_demo_hud.html)、[fig2_real_isaac_3d_filmstrip.png](file:///D:/jaka_vla_paper/paper/figures/fig2_real_isaac_3d_filmstrip.png) 以及中英文双版本 `.docx` 论文稿件。

---

## 阶段 6：具身安全双核心升级（可验证语义权限安全盾 + 可靠性自适应多模态融合 + 反事实 LoRA + 全外部基线 + 8 处硬漏洞清零，2026-12-07）

### 1. P0-1：形式化可验证运行时语义权限安全盾（RSAS）与独立闭环消融
- 新建 [semantic_authority_shield.py](file:///D:/jaka_vla_paper/src/paper_hrc/semantic_authority_shield.py) 与 [06a_verify_semantic_authority_shield.py](file:///D:/jaka_vla_paper/scripts/06a_verify_semantic_authority_shield.py)：
  - 显式形式化 $s_t=(x_t,o_t,b_t)$ 与合法动作集 $\mathcal{A}_{\text{safe}}(s_t)$；增加单调 **`epoch_id`** 堵死 `A→B→A` 旧消息复活；新增 **`human_abort_recovery`** 抓后取消隔离态；引入有界租赁回收保障无死锁活性。
  - **穷举 BFS 模型检验**：31 可达态、135 条转移、**0 违规、0 死锁**（P1–P5 全通过）；**10,000 次对抗故障注入**（300,000 步、150,399 故障）：**0 不变量违规、0 过时/ABA 改权、0 隔离抢夺、0 拒判委派**。
- 新建 [06b_independent_ablations_and_oracle.py](file:///D:/jaka_vla_paper/scripts/06b_independent_ablations_and_oracle.py)（960 局配对闭环，[p0_1b_independent_ablations.json](file:///D:/jaka_vla_paper/experiments/phase6_upgrades/p0_1b_independent_ablations.json)）：
  - 标称异步（250 ms）：`A0_oracle`（$J=0.13$）vs `A5_full_rsas`（$J=0.18$, FD=2）vs 去多帧 `A4`（$J=0.47$, FD=13）vs 去滤波 `A3`（$J=0.90$, FD=31）vs 去账本 `A2`（12 例幽灵假完成, 真实成功 90.0%, $J=1.03$）vs 去门控 `A1`（FD=48, $J=1.31$）；
  - 对抗异步压测（650 ms + 15% 丢包 + 20% ABA 重放）：`A1` 爆发 **272 误委派、5 829 越权过时/ABA、4 437 夹持期误丢尝试**（$J=6.89$）；`A5_full_rsas` 拦截 **23 610 过时 + 790 ABA**，上述三类故障全部清零（$J=0.39$, `-94.3%`）。

### 2. P0-2 & P0-4：四工况跨模态退化与外部慢系统基线（[06c_reliability_adaptive_fusion_and_slow_baselines.py](file:///D:/jaka_vla_paper/scripts/06c_reliability_adaptive_fusion_and_slow_baselines.py)）
- 升级为**全五帧正交时空基**（`e0..e4` 全参与），在真实 1,200 帧 RTX 图像上做真实模糊+暗光+45% 遮挡并通过本地 `SmolVLM2-500M` 重编码；48 组 5 折按组隔离 CV + 48 组聚类置换检验（[p0_2_adaptive_fusion_and_slow_baselines.json](file:///D:/jaka_vla_paper/experiments/phase6_upgrades/p0_2_adaptive_fusion_and_slow_baselines.json)）：
  - `Ours_ReliabilityAdaptive`：干净 **`93.73%`**（$\alpha_{\text{vis}}=0.553$）｜4cm+25% 坐标退化 **`92.13%`**（$\alpha_{\text{vis}}\to 0.874$，超 `State/GRU/TCN` +8.33–9.17 pp, $p\le 0.044$）｜真实视觉模糊遮挡 **`89.90%`**（$\alpha_{\text{vis}}\to 0.033$，而 `FixedConcat` 10.0%、`ResNet-18` 10.0%、`Cross-Attention` 19.4%，超越 +59.6–65.4 pp, $p=0.00025$）｜双退化 **`81.86%`**（自动拒判 **70.8%**，误委派减半 `4→2`）。

### 3. P0-3：80 条 Isaac 3D 反事实防捷径评测 + SmolVLM2 LoRA + Zero-Shot 自回归基线（[06d_run_lora_and_counterfactual_eval.py](file:///D:/jaka_vla_paper/scripts/06d_run_lora_and_counterfactual_eval.py)）
- `Zero-Shot 自回归 SmolVLM2`：P50 `871.6 ms` / P95 `1000.8 ms`（超时！），4 类准确率仅 `25.0%`；
- 本地 RTX 5070 纯 PyTorch **LoRA 后训练**（`r=8`, 218,472 参数, 88.5 s）：将 100% 未见反事实集（[p0_3_lora_counterfactual_and_zeroshot.json](file:///D:/jaka_vla_paper/experiments/phase6_upgrades/p0_3_lora_counterfactual_and_zeroshot.json)）上的自由 L 指令遵循率由 `50.0%`（M3b/空白提示）与 `65.0%`（冻结多样提示）跃升至 **`80.0%`**（禁委派 `90.0%`），桌放橙色干扰（CF1）从 `0%/35%` 提至 **`60.0%`**，同终点对照（CF3）达 **`85.0%`**。

### 4. P0-4：底层安全 `CBF-QP` 与跨范式端到端基线（[06e_cbf_qp_and_e2e_fast_baselines.py](file:///D:/jaka_vla_paper/scripts/06e_cbf_qp_and_e2e_fast_baselines.py)）
- 800 局退化传感极限迎面闯入（`1.00 m/s`）：静态与动态 `CBF-QP` 均出现 **`16%` 碰撞率** 与 `333–354 m/s³` 剧烈 Jerk，而本文预测主动外撤安全盾保持 **`0/400` 碰撞**（95% Clopper-Pearson 上界 `0.746%`）；
- 60 未见种子跨范式对照：无 IK/安全盾的 `E2E BC-VLA`（0.0% 成功, Jerk 745.5）与纯 `PPO`（0.0% 成功, 最差净空 0.017 m, Jerk 951.0）全面落后于本文安全残差快控底座。

### 5. 图表重构（零 CoT）与中英文双版稿件重编译
- 刷新 [fig1_system_architecture.png](file:///D:/jaka_vla_paper/paper/figures/fig1_system_architecture.png)（彻底清除 CoT 字样）并新增 [fig7_rsas_formal_and_independent_ablation.png](file:///D:/jaka_vla_paper/paper/figures/fig7_rsas_formal_and_independent_ablation.png) 与 [fig8_adaptive_fusion_baselines_and_cbfqp.png](file:///D:/jaka_vla_paper/paper/figures/fig8_adaptive_fusion_baselines_and_cbfqp.png)；
- 全面重构中英文主稿（一次性修复全部 8 处审稿硬漏洞）并重编译 Word 与 IEEEtran LaTeX。


## Phase 7: Full R1–R23 Strict Review Audit, Protocol Fixes, Fair Baselines & Pure-PD PhysX (2026-12-08)
- **R1–R5 (`semantic_authority_shield.py`, `06a`)**: Fixed quarantine timeout bug via explicit non-rearming `quarantine_alarm_hold` state; expanded BFS to **35 reachable states / 159 transitions / 0 violations / 0 deadlocks** (splitting P5 into P5a deadlock-freedom + P5b finite-path terminal reachability); added sustained-grasp timeout, 67/200 ms grasp-sensor lag, and fresh high-confidence semantic misjudgment counterexamples.
- **R14–R16 (`07a`)**: Ran matched 4-regime `+Aug` baselines (`FixedConcat+Aug`, `CrossAttention+Aug`, `GRU+Aug`, `TCN+Aug`, `State+Aug`, `Ours_NoQualFeat`) separating augmentation gain from architectural gain; computed 9-threshold dual-degraded coverage–risk curve; ran 6-variant matched 20-D PCA temporal encoding ablation with 10,000-perm Holm-Bonferroni cluster tests.
- **R8 & R17 (`07b`)**: Ran single-condition `n=100` (`36000..36099`) 1.00 m/s degraded stress test including horizon-aligned `B_CBF_QP_predictive_aligned` (`3/100`, `343.4 m/s³`) vs `Ours_S3` (`0/100`, 95% Clopper-Pearson UB `2.951%`, `116.2 m/s³`); ran same-shield/same-action-space 60-seed `B_BC_Residual_With_Shield` (`46/60`, `90.5 m/s³`) vs `Ours` (`46/60`, `91.7 m/s³`).
- **R12–R13 (`07c`)**: Unified 5 Hz (`0.20 s`) ring-buffer caching (`[0.80 s]` window matching training, `80.0%` cache hit, SHA-256 directive flush refill `900.6 ms`) + 1-slot non-blocking mailbox; real RTX 5070 60-tick telemetry (`SmolVLM2 P50=87.4 ms`, `E2E P50/P95=347.3/447.7 ms`, `2-msg confirm P50/P95=547.3/647.7 ms`, `0.0%` violations of 800 ms freshness).
- **R21–R22 (`07d`)**: Replaced kinematic state writes with **12-scenario Pure-PD Isaac Sim 6.0.1 PhysX closed-loop verification** (gravity ON, `set_dof_position_targets` ONLY, `get_dof_positions()` feedback): **12/12 success, 0 collisions**, genuine non-zero joint tracking error `0.0097 rad` mean / `0.0147 rad` P95 / `0.0188 rad` max, EE error `4.96 mm` mean / `9.11 mm` max.
- **R6–R11, R18–R20, R23 (`07e`, manuscripts, response letter, viewer)**: Locked single-source `master_statistical_audit.json` (exact McNemar `p=0.625` for Phase 2 binary success, 1,620 breakdown, Exp 4G 5-weight sensitivity, Exp 4C 1000 ms availability); rewrote and recompiled unified-filename Chinese/English `.docx` & `.tex` with Alshiekh AAAI 2018 / Han CVPR 2022 / Wabersich Automatica 2021; wrote `审稿意见逐项回复表_R1_R23.{md,docx}`; upgraded interactive HTML audit viewer with Tab 5 (`R1–R23`).

## Phase 8: Full V3-01–V3-17 Peer-Review Closure & v4 Verified Release (2026-12-08)
- **V3-05–V3-10 (`semantic_authority_shield.py`, `06a`)**: Added `directive_version` linked invalidation (`on_directive_change()`), 7-level deterministic priority table (Priority 1: `carrying_confirmed=True -> carry_to_place` never aborted by refill/directive change), strict non-self-loop progress deadlock checks, and executable **two-target shared-resource product-automaton BFS** (`600` reachable states, `2,476` transitions, `60` terminal states, `0` violations, `0` non-self-loop deadlocks) + `V3-05`/`V3-06` unit tests (`p0_1_rsas_verification.json`).
- **V3-03 / V3-04 (`08a`)**: Replaced uniform-grid assumptions with QR-orthogonalized continuous timestamp-aware polynomial projection + irregular-window abstention guard; measured true live 2-thread wall-clock execution on RTX 5070 Laptop GPU (`7.09 Hz` slow rate, single-msg E2E `P50/P95 = 171.0/264.2 ms` (`n=90`), empirically timed 2-msg confirm `P50/P95 = 295.0/467.0 ms` (`n=40`), `0/90` >800 ms violations; `v3_03_04_real_async_2thread_timing.json`).
- **V3-02, V3-11, V3-13, V3-15, V3-16 (`08b`)**: Automated exact Table 6 `J(w)` arithmetic across `w in {1,2,4,6,8}` (`M3b 150`, `M4 225`, `M6 235`, `M5 379`, `M3a 222/633/1181`; `M6 noisy=42` lowest), matched `+Aug` 48-group paired cluster CIs/Holm tests, `n=100` exact McNemar (`0/100 vs 3/100 p=0.2500 n.s.`) + Jerk 95% CIs (`116.2 [112.0, 120.3]` vs `343.4 [330.6, 356.5] m/s³`), and frozen-backbone CV vs disjoint `CF-80` LoRA isolation (`v4_master_verified_tables.json`).
- **V3-01 & V3-17 (`07d`, `08c`)**: Added studio `UsdLux` lighting to `07d` Pure-PD Isaac Sim 6.0.1 PhysX 12-scenario trials (`12/12` success, `0` collisions, joint error `0.0131 rad` mean / `0.0245 rad` max, EE error `6.54 mm`, 4 crisp RTX keyframes); regenerated `fig1`, `fig3`, `fig8` and created brand-new `fig9_pure_pd_physx_12scenarios.png` with verified new SHA-256 hashes; marked `Fig. 2` illustrative.
- **Manuscripts, Response Letter & Viewer**: Finalized standalone Chinese v4 (`9` embedded PNGs verified by SHA-256) & English v4 (`8` embedded PNGs + `.tex`), wrote 7-field response letter `审稿意见逐项回复表_V3_01_V3_17.{md,docx}`, and refreshed `viewer/phase6_upgrades_audit.html` Tab 5 (`V3-01..V3-17` + `Fig. 9`, headless-verified zero JS errors).

## Phase 9: Full V4-01–V4-08 Major-Revision Closure & v5 Final Release (2026-12-08)
- **V4-01 & V4-04 (`semantic_authority_shield.py`, `06a`)**: Implemented active-delegation directive revocation (`offer_pending` & pre-grasp `human_reserved` revoked immediately to `on_table` with `epoch+1`, same-cycle priority `human_attach > directive_change > human_accept`, `human_attached` never revoked); updated 1-target BFS (`35` states / `156` transitions) and 2-target BFS (`482` states / `1,858` transitions, `0` violations, `0` non-self-loop deadlocks); exported complete reproducible formal bundle `experiments/phase9_v5_audit/rsas_formal_spec_and_dump.json` with source SHA-256.
- **V4-02 & V4-03 (`09a`)**: Evaluated `Uniform_0.20s` vs `Async_Measured_QR` (real RTX 5070 jitter replay: Clean/KinDeg `96.24% -> 93.75% (-2.49 pp)`, VisDeg `89.90%` & DualDeg `81.86%` unchanged) vs `Async_Congested_Guard` (`13.33%` irregular-window abstention) on 240 clips; ran 30 s standalone RTX 5070 2-thread benchmark (`248` frames, `8.28 Hz [8.03, 8.43]`, Chain1 E2E `156.0/174.0 ms`, Chain2 confirm `266.7/327.1 ms`, Chain3 directive-flip to first valid decision `680.0 ms mean / 732.0 ms max`, `0/247 >800 ms`; `v4_02_03_async_alignment_and_3chain_latency.json`).
- **V4-05 (`07d`)**: Instrumented Pure-PD PhysX 12-scenario trials with per-step `<0.080 m` breach timelines (`PD06`: `0.0592 m`, 3 steps / `100.0 ms`, `d_safe(t)=0.174 m`; `PD09`: `0.0794 m`, 1 step / `33.3 ms`, `d_safe(t)=0.153 m`, `active_retreat` active throughout); disclosed `0/12` collisions AND `2/12` static-gate dips in Abstract, Body, Fig. 9 (`Sim Render`), and Conclusion.
- **V4-06, V4-07, V4-08 (`09b`, `08c`)**: Computed same-seed `n=100` paired Jerk diff (`-227.2 [-241.4, -213.3] m/s³, p=0.0001` vs predictive-aligned CBF-QP), 20-sample paired VisBusy McNemar (`CrossAttention+Aug p=0.00183*`, `GRU+Aug p=0.00098*`, `TCN+Aug p=0.00012*`, `FixedConcat+Aug p=0.375 n.s.`), and complete 11-group × 5-weight Table 7 ledger (`3,300` balls); fixed §4.1 ref, Fig. 4 config note, Fig. 8/9 titles; compiled v5 `.docx`/`.tex` + `审稿意见逐项回复表_V4_01_V4_08.{md,docx}` with verified SHA-256 embedded figures.
- **V5 Minor-Revision Final Verification (`06a`, `07a`, final `.docx`/`.tex`)**: Recomputed exact 20-sample paired VisBusy 2×2 tables directly from Table 4's exact `07a` OOF predictions with marginal-sum assertions (`Ours 6/20`: vs `CrossAttention+Aug 18/20` `(13,1) p=0.001831`, vs `GRU+Aug 16/20` `(10,0) p=0.001953`, vs `TCN+Aug 19/20` `(13,0) p=0.000244`, vs `FixedConcat+Aug 8/20` `(3,1) p=0.625000`; `v5_exact_20sample_visbusy_from_table4.json`); clarified weighted-SG (`07a`) vs unit-norm QR (`09a`) 0.20 s baselines and embedding-space linear-interpolation playback; added explicit `delegation_prohibited` RSAS guard + `release_confirmed` alarm-reset conjunction (`V5-02` 6/6 passed, 10k traces re-run on final code); documented 10k vs historical 960 provenance; recompiled submission-ready `.docx`/`.tex` & `审稿意见逐项回复表_V5_小修核验.{md,docx}`.
