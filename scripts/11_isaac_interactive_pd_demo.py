r"""Real-Time Interactive Human-Robot Collaboration Demo INSIDE NVIDIA Isaac Sim 6.0.1!

Features:
  - REAL Isaac Sim 6.0.1 GUI 3D Viewport (JAKA ZU7 USD + Conveyor + Red/Blue Balls + Human Arm + Tool Prop)
  - REAL 60 Hz PhysX Gravity-Enabled Pure-PD Actuator Dynamics (ZERO runtime set_dof_positions!)
  - REAL Trained Residual PPO Fast Policy (residual_ppo_fast_actor_v2.npz) + 0.85 s Predictive Safety Shield
  - REAL Trained 18-D Historical Trajectory Slow System (intent_slow_state_only_v1.npz) + RSAS Automaton
  - Companion Browser Control & Telemetry HUD on http://127.0.0.1:8766 (pure stdlib ThreadingHTTPServer,
    zero extra pip dependencies inside Isaac Sim's bundled Python!)

Launch via:
  D:\jaka_vla_paper\启动IsaacSim真实动力学交互演示.bat
"""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from isaacsim import SimulationApp

app = SimulationApp({"headless": False, "renderer": "RayTracedLighting", "width": 1024, "height": 640})

import omni.timeline
from isaacsim.core.experimental.objects import Cube, Cylinder, Sphere
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.simulation_manager import SimulationManager
import isaacsim.core.experimental.utils.stage as su
from pxr import PhysxSchema, UsdLux, UsdPhysics

from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    LABEL_TO_IDX,
    TemporalCommitmentFilter,
    extract_causal_state_18d,
    load_ensemble_bundle,
    predict_ensemble_proba,
)
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import (
    HUMAN_DROP_WP_GOAL,
    ROBOT_DROP_EE_GOAL,
    _build_obs_row_for_slow_model,
    _compute_causal_feats_from_history,
)
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig
from paper_hrc.semantic_authority_shield import (
    RuntimeSemanticAuthorityShield,
    SemanticProposal,
    VerifiedOwnershipAutomaton,
)


COMPANION_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>Isaac Sim 6.0.1 真实动力学人机协作 · 伴随控手与 HUD 面板</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --blue: #38bdf8; --green: #22c55e;
    --amber: #f59e0b; --red: #ef4444; --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: "Segoe UI", "Microsoft YaHei", sans-serif; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 8px 14px; display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  header h1 { font-size: 15px; font-weight: 700; color: #fff; }
  header .sub { font-size: 11px; color: var(--muted); }
  .toolbar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  button, select {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 5px 9px; border-radius: 6px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--blue); background: #26354d; }
  button.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  button.warn { background: #92400e; border-color: #f59e0b; color: #fff; }
  button.danger { background: #991b1b; border-color: #ef4444; color: #fff; }
  button.good { background: #166534; border-color: #22c55e; color: #fff; }

  .main { flex: 1; display: grid; grid-template-columns: 1.05fr 380px; gap: 10px; padding: 10px; min-height: 0; }
  .pad-wrap {
    position: relative; background: #09101f; border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }
  .pad-wrap .tag {
    position: absolute; top: 8px; left: 10px; background: rgba(15,23,42,0.86);
    border: 1px solid var(--border); padding: 4px 9px; border-radius: 6px; font-size: 12px; pointer-events: none;
  }
  .pad-wrap .hint {
    position: absolute; bottom: 8px; left: 10px; background: rgba(15,23,42,0.86);
    padding: 4px 9px; border-radius: 6px; font-size: 11px; color: var(--muted); pointer-events: none;
  }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }

  .right-col { display: flex; flex-direction: column; gap: 8px; overflow-y: auto; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; }
  .card h2 { font-size: 13px; color: var(--blue); margin-bottom: 7px; display: flex; justify-content: space-between; align-items: center; }
  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 12px; }
  .kv { background: var(--card); padding: 5px 8px; border-radius: 6px; }
  .kv .k { color: var(--muted); font-size: 11px; }
  .kv .v { font-weight: 700; font-size: 12.5px; margin-top: 2px; }
  .prob-row { margin-bottom: 5px; }
  .prob-hdr { display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 2px; }
  .bar-bg { height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; }
  .bar-fg { height: 100%; transition: width 0.08s; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; font-weight: 700; }
  .b-blue { background: rgba(56,189,248,0.2); color: #38bdf8; }
  .b-green { background: rgba(34,197,94,0.2); color: #4ade80; }
  .b-amber { background: rgba(245,158,11,0.2); color: #fbbf24; }
  .b-red { background: rgba(239,68,68,0.25); color: #f87171; }
  .controls-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .log-box {
    max-height: 140px; overflow-y: auto; font-size: 11px; line-height: 1.45;
    background: #090e1a; border-radius: 6px; padding: 6px 8px; border: 1px solid #1e293b;
  }
  .log-info { color: #cbd5e1; } .log-good { color: #4ade80; } .log-warn { color: #fbbf24; } .log-danger { color: #f87171; font-weight: 600; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Isaac Sim 6.0.1 真实动力学联动控手与 HUD</h1>
    <div class="sub">左侧请放置 Isaac Sim 3D 窗口 · 本面板实时同步 60 Hz 开启重力纯 PD 物理积分、RSAS 权限与慢系统语义</div>
  </div>
  <div class="toolbar">
    <select id="modeSel">
      <option value="full">完整系统 (慢系统+RSAS+残差PPO+安全盾)</option>
      <option value="fast_only">仅快系统 (去掉慢系统·纯被动避障抢球)</option>
      <option value="no_rl">去掉残差PPO (仅标称IK+安全盾)</option>
    </select>
    <label style="font-size:12px;color:#94a3b8;">带速 <input id="beltSlider" type="range" min="0" max="0.075" step="0.005" value="0.025" style="width:65px;vertical-align:middle;"></label>
    <button id="btnNoise">3cm噪声: 关</button>
    <button id="btnAutoAcc">自动接受委派: 关</button>
    <button id="btnRespawn">投放新球 (B)</button>
    <button id="btnPause">暂停 (Space)</button>
    <button id="btnReset">重置 (R)</button>
  </div>
</header>

<div class="main">
  <div class="pad-wrap">
    <div class="tag">俯视精准控手区（在画面内移动鼠标即实时移动 Isaac Sim 里的黄色人手 · 滚轮升降 Z · 左键抓/放球 · Shift 加速）</div>
    <canvas id="cv2d"></canvas>
    <div class="hint">快捷键：WASD 移手 | Q/E 或滚轮 升降 Z | G/左键 抓放球 | Y 接受委派 | N 拒绝 | X 抓后取消隔离 | F 报警复位 | T 手持工具 | P 禁委派</div>
  </div>

  <div class="right-col">
    <div class="card">
      <h2>PhysX 纯 PD 动力学与物理安全 <span id="retreatBadge" class="badge b-green">连接中...</span></h2>
      <div class="kv-grid">
        <div class="kv"><div class="k">人机表面净空 d_human</div><div class="v" id="valClr">--</div></div>
        <div class="kv"><div class="k">真实 PD 关节跟踪误差</div><div class="v" id="valPdErr">--</div></div>
        <div class="kv"><div class="k">末端 Jerk / 碰撞数</div><div class="v" id="valJerk">--</div></div>
        <div class="kv"><div class="k">已完成 (机 / 人 / 漏)</div><div class="v" id="valScore">0 / 0 / 0</div></div>
      </div>
      <div style="margin-top:7px;">
        <div class="prob-hdr"><span>净空安全条 (0.08m 静态门限 | 0.205m 外撤触发)</span><span id="valShieldTag">none</span></div>
        <div class="bar-bg"><div id="clrBar" class="bar-fg" style="width:100%;background:#22c55e;"></div></div>
      </div>
    </div>

    <div class="card">
      <h2>慢系统 4 分类语义概率 <span id="valConfEnt" style="font-size:11px;color:#94a3b8;">--</span></h2>
      <div id="probBox"></div>
    </div>

    <div class="card">
      <h2>RSAS 语义权限桥接层 <span id="valDir" class="badge b-blue">允许委派 v1</span></h2>
      <div class="kv-grid" style="margin-bottom:6px;">
        <div class="kv"><div class="k">RSAS 最终授权</div><div class="v" id="valAuth">--</div></div>
        <div class="kv"><div class="k">确认 / 原因</div><div class="v" id="valReason" style="font-size:11px;">--</div></div>
        <div class="kv"><div class="k">红球状态</div><div class="v" id="valRed" style="font-size:11px;">--</div></div>
        <div class="kv"><div class="k">蓝球状态</div><div class="v" id="valBlue" style="font-size:11px;">--</div></div>
      </div>
      <div class="controls-grid">
        <button id="btnAccept" class="good">接受委派 (Y)</button>
        <button id="btnReject">拒绝委派 (N)</button>
        <button id="btnGrasp">抓球 / 松手 (G)</button>
        <button id="btnCancel" class="danger">抓后取消隔离 (X)</button>
        <button id="btnTool">手持工具忙碌 (T)</button>
        <button id="btnProhibit" class="warn">口头禁止委派 (P)</button>
        <button id="btnAlarmReset" style="grid-column: span 2;">报警态人工复位 (F · 需人手撤离 ≥0.14m)</button>
      </div>
    </div>

    <div class="card" style="flex:1;min-height:125px;display:flex;flex-direction:column;">
      <h2>实时事件日志</h2>
      <div id="logBox" class="log-box" style="flex:1;"></div>
    </div>
  </div>
</div>

<script>
let handZ = 0.28, shiftHeld = false, lastMoveSent = 0, lastLogKey = "";

function sendCmd(obj) {
  fetch("/api/cmd", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(obj)
  }).catch(() => {});
}

document.getElementById("modeSel").onchange = e => sendCmd({type: "set_mode", mode: e.target.value});
document.getElementById("beltSlider").oninput = e => sendCmd({type: "set_belt_speed", speed: parseFloat(e.target.value)});
document.getElementById("btnNoise").onclick = () => sendCmd({type: "toggle_noise"});
document.getElementById("btnAutoAcc").onclick = () => sendCmd({type: "toggle_auto_accept"});
document.getElementById("btnRespawn").onclick = () => sendCmd({type: "respawn"});
document.getElementById("btnPause").onclick = () => sendCmd({type: "toggle_pause"});
document.getElementById("btnReset").onclick = () => sendCmd({type: "reset"});
document.getElementById("btnAccept").onclick = () => sendCmd({type: "accept_offer"});
document.getElementById("btnReject").onclick = () => sendCmd({type: "reject_offer"});
document.getElementById("btnGrasp").onclick = () => sendCmd({type: "toggle_grasp"});
document.getElementById("btnCancel").onclick = () => sendCmd({type: "post_grasp_cancel"});
document.getElementById("btnTool").onclick = () => sendCmd({type: "toggle_tool"});
document.getElementById("btnProhibit").onclick = () => sendCmd({type: "toggle_prohibit"});
document.getElementById("btnAlarmReset").onclick = () => sendCmd({type: "operator_reset_alarm"});

window.addEventListener("keydown", e => {
  if (e.key === "Shift") shiftHeld = true;
  const k = e.key.toLowerCase();
  const step = shiftHeld ? 0.055 : 0.03;
  if (k === "w" || e.key === "ArrowUp") sendCmd({type: "hand_delta", dy: step});
  else if (k === "s" || e.key === "ArrowDown") sendCmd({type: "hand_delta", dy: -step});
  else if (k === "a" || e.key === "ArrowLeft") sendCmd({type: "hand_delta", dx: -step});
  else if (k === "d" || e.key === "ArrowRight") sendCmd({type: "hand_delta", dx: step});
  else if (k === "q") { handZ = Math.min(0.55, handZ + 0.03); sendCmd({type: "hand_delta", dz: 0.03}); }
  else if (k === "e") { handZ = Math.max(0.15, handZ - 0.03); sendCmd({type: "hand_delta", dz: -0.03}); }
  else if (k === "g") sendCmd({type: "toggle_grasp"});
  else if (k === "y") sendCmd({type: "accept_offer"});
  else if (k === "n") sendCmd({type: "reject_offer"});
  else if (k === "x") sendCmd({type: "post_grasp_cancel"});
  else if (k === "f") sendCmd({type: "operator_reset_alarm"});
  else if (k === "t") sendCmd({type: "toggle_tool"});
  else if (k === "p") sendCmd({type: "toggle_prohibit"});
  else if (k === "b") sendCmd({type: "respawn"});
  else if (k === "r") sendCmd({type: "reset"});
  else if (k === " ") { e.preventDefault(); sendCmd({type: "toggle_pause"}); }
});
window.addEventListener("keyup", e => { if (e.key === "Shift") shiftHeld = false; });
window.addEventListener("wheel", e => {
  const dz = e.deltaY < 0 ? 0.025 : -0.025;
  handZ = Math.max(0.15, Math.min(0.55, handZ + dz));
  sendCmd({type: "hand_delta", dz});
}, {passive: true});

const cv2d = document.getElementById("cv2d");
const XMIN = -0.22, XMAX = 0.82, YMIN = -1.55, YMAX = -0.52;
cv2d.addEventListener("mousemove", ev => {
  const now = performance.now();
  if (now - lastMoveSent < 28) return;
  lastMoveSent = now;
  const r = cv2d.getBoundingClientRect();
  const u = (ev.clientX - r.left) / r.width;
  const v = (ev.clientY - r.top) / r.height;
  sendCmd({type: "hand_target", x: XMIN + u * (XMAX - XMIN), y: YMAX - v * (YMAX - YMIN), z: handZ, turbo: shiftHeld});
});
cv2d.addEventListener("mousedown", ev => { if (ev.button === 0) sendCmd({type: "toggle_grasp"}); });

const LABEL_ZH = {
  continue_robot_grasp: "继续机械臂抓取 (continue)",
  delegate_to_human: "主动委派人工 (delegate)",
  wait_for_target: "保守等待观察 (wait)",
  carry_to_place: "夹持搬运投放 (carry)"
};
const LABEL_COL = ["#38bdf8", "#22c55e", "#f59e0b", "#a855f7"];

function draw2D(s) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv2d.clientWidth, h = cv2d.clientHeight;
  if (cv2d.width !== Math.round(w * dpr) || cv2d.height !== Math.round(h * dpr)) {
    cv2d.width = Math.round(w * dpr); cv2d.height = Math.round(h * dpr);
  }
  const ctx = cv2d.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#09101f"; ctx.fillRect(0, 0, w, h);
  const toX = x => ((x - XMIN) / (XMAX - XMIN)) * w;
  const toY = y => ((YMAX - y) / (YMAX - YMIN)) * h;
  const scaleX = w / (XMAX - XMIN);

  ctx.fillStyle = "#1e293b";
  ctx.fillRect(toX(-0.20), toY(-0.94), toX(0.76) - toX(-0.20), toY(-1.10) - toY(-0.94));
  ctx.strokeStyle = "#475569"; ctx.strokeRect(toX(-0.20), toY(-0.94), toX(0.76) - toX(-0.20), toY(-1.10) - toY(-0.94));
  ctx.fillStyle = "#64748b"; ctx.font = "12px sans-serif";
  ctx.fillText("← 传送带 (-X)", toX(0.26), toY(-0.955));

  ctx.beginPath(); ctx.arc(toX(0.14), toY(-1.20), 0.11 * scaleX, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(34,197,94,0.16)"; ctx.fill();
  ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2; ctx.stroke();
  ctx.fillStyle = "#86efac"; ctx.fillText("共享放置区", toX(0.08), toY(-1.20));

  ctx.beginPath();
  s.links.forEach((p, i) => { if (i === 0) ctx.moveTo(toX(p[0]), toY(p[1])); else ctx.lineTo(toX(p[0]), toY(p[1])); });
  ctx.strokeStyle = s.retreat ? "#f97316" : "#38bdf8"; ctx.lineWidth = 7; ctx.lineCap = "round"; ctx.stroke();
  ctx.beginPath(); ctx.arc(toX(s.ee[0]), toY(s.ee[1]), 6, 0, Math.PI * 2);
  ctx.fillStyle = "#f8fafc"; ctx.fill();

  Object.entries(s.targets).forEach(([tid, rec]) => {
    if (rec.phase === "robot_completed" || rec.phase === "human_completed" || rec.phase === "missed") return;
    const bx = toX(rec.pos[0]), by = toY(rec.pos[1]);
    if (rec.owner === "quarantine") {
      ctx.beginPath(); ctx.arc(bx, by, 0.14 * scaleX, 0, Math.PI * 2);
      ctx.strokeStyle = "#ef4444"; ctx.setLineDash([5, 4]); ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.beginPath(); ctx.arc(bx, by, 10, 0, Math.PI * 2);
    ctx.fillStyle = rec.color === "red" ? "#ef4444" : "#3b82f6"; ctx.fill();
    ctx.strokeStyle = rec.phase === "offer_pending" ? "#f59e0b" : "#fff"; ctx.lineWidth = 2; ctx.stroke();
  });

  ctx.beginPath();
  ctx.moveTo(toX(s.human_cap[0][0]), toY(s.human_cap[0][1]));
  ctx.lineTo(toX(s.human_cap[1][0]), toY(s.human_cap[1][1]));
  ctx.strokeStyle = s.human_available ? "#facc15" : "#fb923c"; ctx.lineWidth = 15; ctx.lineCap = "round"; ctx.stroke();
  ctx.beginPath(); ctx.arc(toX(s.human_wp[0]), toY(s.human_wp[1]), 7, 0, Math.PI * 2);
  ctx.fillStyle = "#fef08a"; ctx.fill();
  ctx.fillStyle = "#fef08a"; ctx.fillText(`Z=${s.human_wp[2].toFixed(2)}m`, toX(s.human_wp[0]) + 10, toY(s.human_wp[1]) - 8);
}

function updateHUD(s) {
  document.getElementById("valClr").textContent = `${s.h_clr.toFixed(3)} m`;
  document.getElementById("valClr").style.color = s.h_clr < 0.08 ? "#ef4444" : (s.h_clr < 0.205 ? "#f59e0b" : "#4ade80");
  document.getElementById("valPdErr").textContent = `${s.pd_err_rad.toFixed(4)} rad (${s.pd_err_mm.toFixed(1)} mm)`;
  document.getElementById("valJerk").textContent = `${s.jerk.toFixed(1)} m/s³ / ${s.collisions} 碰`;
  document.getElementById("valScore").textContent = `${s.robot_done} / ${s.human_done} / ${s.missed}`;
  document.getElementById("valShieldTag").textContent = s.shield_tag;

  const rb = document.getElementById("retreatBadge");
  if (s.retreat) { rb.textContent = "主动外撤中 (Active Retreat)"; rb.className = "badge b-red"; }
  else if (s.shield_tag !== "none") { rb.textContent = "安全减速干预"; rb.className = "badge b-amber"; }
  else { rb.textContent = "PhysX 60Hz 纯PD运行中"; rb.className = "badge b-green"; }

  const pct = Math.max(0, Math.min(100, (s.h_clr / 0.40) * 100));
  const cb = document.getElementById("clrBar");
  cb.style.width = `${pct}%`;
  cb.style.background = s.h_clr < 0.08 ? "#ef4444" : (s.h_clr < 0.205 ? "#f59e0b" : "#22c55e");

  document.getElementById("valConfEnt").textContent = `C=${s.conf.toFixed(2)}  H=${s.ent.toFixed(2)}`;
  let phtml = "";
  s.labels.forEach((lb, i) => {
    const p = (s.probs[i] * 100).toFixed(1);
    phtml += `<div class="prob-row"><div class="prob-hdr"><span>${LABEL_ZH[lb] || lb}</span><span>${p}%</span></div>` +
      `<div class="bar-bg"><div class="bar-fg" style="width:${p}%;background:${LABEL_COL[i]};"></div></div></div>`;
  });
  document.getElementById("probBox").innerHTML = phtml;

  const vd = document.getElementById("valDir");
  if (s.prohibit_delegation) { vd.textContent = `禁止委派 v${s.directive_version}`; vd.className = "badge b-red"; }
  else { vd.textContent = `允许委派 v${s.directive_version}`; vd.className = "badge b-blue"; }

  document.getElementById("valAuth").textContent = s.auth_act;
  document.getElementById("valReason").textContent = `streak ${s.streak}/2 · ${s.auth_reason}`;
  const activeBalls = Object.entries(s.targets).filter(([_, r]) => !["robot_completed","human_completed","missed"].includes(r.phase));
  document.getElementById("valRed").textContent = activeBalls[0] ? `${activeBalls[0][0]} · ${activeBalls[0][1].owner} · ${activeBalls[0][1].phase}` : "无活跃目标";
  document.getElementById("valBlue").textContent = activeBalls[1] ? `${activeBalls[1][0]} · ${activeBalls[1][1].owner} · ${activeBalls[1][1].phase} (共${activeBalls.length}球)` : `共 ${activeBalls.length} 颗在途球`;

  document.getElementById("btnNoise").textContent = `3cm噪声: ${s.noise ? "开" : "关"}`;
  document.getElementById("btnNoise").className = s.noise ? "active" : "";
  document.getElementById("btnAutoAcc").textContent = `自动接受委派: ${s.auto_accept ? "开" : "关"}`;
  document.getElementById("btnAutoAcc").className = s.auto_accept ? "active" : "";
  document.getElementById("btnTool").textContent = s.human_available ? "手持工具忙碌 (T): 空手" : "手持工具忙碌 (T): 忙碌中";
  document.getElementById("btnTool").className = s.human_available ? "" : "warn";
  document.getElementById("btnProhibit").textContent = s.prohibit_delegation ? "口头禁止委派 (P): 已禁止" : "口头禁止委派 (P): 允许中";
  document.getElementById("btnProhibit").className = s.prohibit_delegation ? "danger" : "warn";

  const logKey = s.events.length ? `${s.events[0].t}_${s.events[0].msg}` : "";
  if (logKey !== lastLogKey) {
    lastLogKey = logKey;
    document.getElementById("logBox").innerHTML = s.events.map(e => `<div class="log-${e.level}">[${e.t.toFixed(1)}s] ${e.msg}</div>`).join("");
  }
}

async function poll() {
  try {
    const r = await fetch("/api/state");
    if (r.ok) {
      const s = await r.json();
      updateHUD(s);
      draw2D(s);
    }
  } catch (e) {}
  setTimeout(poll, 38);
}
poll();
</script>
</body>
</html>
"""


class IsaacInteractiveController:
    def __init__(self) -> None:
        self.cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
        rcfg, scfg, tcfg, hcfg = self.cfg["robot"], self.cfg["safety"], self.cfg["task"], self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        self.dt = float(self.cfg["sim"]["control_dt"])
        self.ik = JakaURDFKinematics.from_urdf(
            self.cfg["assets"]["urdf_path"],
            rcfg["joint_names"],
            rcfg["ee_link_name"],
            base_position=rcfg["base_position"],
            base_quat_wxyz=rcfg["base_quat_wxyz"],
            tool_offset_xyz=rcfg["ik_tcp_offset_xyz"],
            self_link_radius=float(self_cfg["link_radius_m"]),
        )
        self.home_q = np.asarray(rcfg["home_q"], float)
        self.reset_position = np.asarray(tcfg["reset_position"], float)
        self.place_position = np.array([0.14, -1.19, 0.245], float)
        self.pre_grasp_offset = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
        self.grasp_offset = np.asarray(tcfg["grasp_offset_xyz"], float)
        self.carry_offset = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
        self.workpoint_offset = np.asarray(hcfg["workpoint_offset_xyz"], float)
        self.h_radius = float(hcfg["radius"])
        self.h_length = float(hcfg["length"])
        self.h_axis = np.asarray(hcfg["nominal_axis"], float)
        self.h_axis /= max(float(np.linalg.norm(self.h_axis)), 1e-9)

        self.safety_cfg = SafetyConfig.from_dict(
            scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"])
        )
        self.shield = PredictiveSafetyShield(self.safety_cfg)
        self.fast_actor = FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")
        self.slow_bundle = load_ensemble_bundle(ROOT / "models" / "intent_slow_state_only_v1.npz")

        q0 = self.home_q.copy()
        for _ in range(120):
            q0, _, _ = self.ik.step_ik(
                q0, self.reset_position, posture_center=self.home_q, posture_gain=0.40,
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
            )
        self.init_q = q0.copy()

        # Build Real Isaac Sim 6.0.1 Scene with Gravity-Enabled Pure-PD Drives
        su.create_new_stage()
        stage = su.get_current_stage()
        light = UsdLux.DistantLight.Define(stage, "/World/Light")
        light.CreateAngleAttr(0.5)
        light.CreateIntensityAttr(2300.0)
        dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome.CreateIntensityAttr(420.0)

        Cube("/World/Table", sizes=[1.0], positions=[[0.32, -1.00, 0.03]], scales=[[1.6, 1.0, 0.06]], colors="#e2e8f0")
        Cube("/World/Belt", sizes=[1.0], positions=[[0.38, -1.02, 0.10]], scales=[[1.20, 0.16, 0.06]], colors="#94a3b8")
        Cube("/World/SharedDropZone", sizes=[1.0], positions=[[0.14, -1.20, 0.14]], scales=[[0.26, 0.22, 0.032]], colors="#10b981")

        su.add_reference_to_stage(usd_path=self.cfg["assets"]["usd_path"], path="/World/JAKA")
        XformPrim("/World/JAKA", positions=[rcfg["base_position"]], reset_xform_op_properties=True)
        for prim in stage.Traverse():
            p_str = str(prim.GetPath())
            if p_str.startswith("/World/JAKA"):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(False)
                if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                    drv = UsdPhysics.DriveAPI.Get(prim, "angular")
                    drv.GetStiffnessAttr().Set(2.0e4)
                    drv.GetDampingAttr().Set(1.2e3)

        self.red_pool = [Sphere(f"/World/RedBall_{i}", radii=[0.032], positions=[[0.52, -1.01, -5.0]], colors="#ef4444") for i in range(3)]
        self.blue_pool = [Sphere(f"/World/BlueBall_{i}", radii=[0.032], positions=[[0.66, -1.03, -5.0]], colors="#3b82f6") for i in range(3)]
        self.hand_prim = Cylinder("/World/HumanArm", radii=[self.h_radius], heights=[self.h_length], axes=["Y"], positions=[[0.42, -1.47, 0.30]], colors="#facc15")
        self.tool_prim = Cube("/World/ToolProp", sizes=[1.0], positions=[[0.42, -1.36, -5.0]], scales=[[0.035, 0.14, 0.035]], colors="#f97316")

        try:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=np.array([1.55, -2.22, 1.32]), target=np.array([0.32, -1.06, 0.30]))
        except Exception:
            pass

        SimulationManager.setup_simulation(dt=1.0 / 60.0)
        omni.timeline.get_timeline_interface().play()
        for _ in range(8):
            SimulationManager.step(steps=1)
            app.update()

        self.robot = Articulation("/World/JAKA/Geometry")
        self.dof_indices = self.robot.get_dof_indices(rcfg["joint_names"]).numpy().tolist()

        self.lock = threading.Lock()
        self.cmd_queue: deque[dict[str, Any]] = deque()
        self.latest_state: dict[str, Any] = {}
        self.latest_state_bytes: bytes = b"{}"

        self.mode = "full"
        self.belt_speed = 0.025
        self.sensor_noise_enabled = False
        self.auto_accept_offer = False
        self.paused = False
        self.rng = np.random.default_rng(2026)

        self.reset()

    def _log_event(self, msg: str, level: str = "info") -> None:
        self.events.appendleft({"t": round(self.t, 2), "msg": msg, "level": level})

    def _reset_robot_once(self, q0: np.ndarray) -> np.ndarray:
        ql = [float(x) for x in q0]
        self.robot.set_dof_positions(ql, dof_indices=self.dof_indices)
        try:
            self.robot.set_dof_velocities([0.0] * len(ql), dof_indices=self.dof_indices)
        except Exception:
            pass
        self.robot.set_dof_position_targets(ql, dof_indices=self.dof_indices)
        SimulationManager.step(steps=4)
        app.update()
        return self.robot.get_dof_positions(dof_indices=self.dof_indices).numpy().reshape(-1).astype(float)

    def reset(self) -> None:
        self.t = 0.0
        self.step_idx = 0
        self.q = self._reset_robot_once(self.init_q)
        self.ee = self.ik.fk(self.q)
        self.prev_ee = self.ee.copy()
        self.prev_vel = np.zeros(3, float)
        self.prev_acc = np.zeros(3, float)
        self.prev_res = np.zeros(3, float)
        self.last_jerk = 0.0
        self.last_h_clr = 0.50
        self.last_pd_err_rad = 0.0
        self.last_pd_err_mm = 0.0
        self.last_shield_tag = "none"
        self.last_retreat = False
        self.collisions = 0
        self.robot_done_total = 0
        self.human_done_total = 0
        self.missed_total = 0

        self.human_wp = np.array([0.42, -1.36, 0.30], float)
        self.human_target_wp = self.human_wp.copy()
        self.human_vel = np.zeros(3, float)
        self.human_turbo = False
        self.human_available = True
        self.prohibit_delegation = False
        self.directive_version = 1
        self.cache_refill_until_t = 0.0
        self.human_holding_tid: str | None = None

        self.shield.reset()
        self.flt = TemporalCommitmentFilter()
        self.rsas = RuntimeSemanticAuthorityShield(
            delegate_min_confidence=0.72, max_entropy=0.62, min_reliability=0.25,
            max_result_age_s=0.80, delegate_confirm_count=2,
        )
        self.auto = VerifiedOwnershipAutomaton(
            shared_drop_wp=np.array([0.14, -1.20, 0.19], float), drop_radius_m=0.075,
            offer_expiry_s=2.0, reserved_lease_s=4.5, abort_clear_radius_m=0.14, human_grasp_radius_m=0.085,
        )
        self.events: deque[dict[str, Any]] = deque(maxlen=28)
        self.ball_seq = 0
        self.auto.targets.clear()
        self.human_holding_tid = None
        self.carried_tid = None
        self.active_tid = None
        self.stage = "pre_grasp"
        self._spawn_one_random_ball(x_override=float(self.rng.uniform(0.42, 0.52)))
        self._spawn_one_random_ball(x_override=float(self.rng.uniform(0.61, 0.71)))
        self.next_spawn_t = float(self.rng.uniform(2.2, 4.0))

        self.hist_t: deque[float] = deque(maxlen=90)
        self.hist_hc: deque[np.ndarray] = deque(maxlen=90)
        self.hist_wp: deque[np.ndarray] = deque(maxlen=90)
        self.pending_props: list[tuple[float, SemanticProposal]] = []
        self.latest_prop: SemanticProposal | None = None
        self.next_slow_t = 0.0
        self.last_probs = [0.7, 0.1, 0.1, 0.1]
        self.last_auth_act = "continue_robot_grasp"
        self.last_auth_reason = "init"
        self.last_conf = 0.70
        self.last_ent = 0.40
        self.last_streak = 0
        self._log_event("Isaac Sim 6.0.1 开启重力纯 PD 闭环已就绪！移动右侧鼠标控制黄色人手", "good")
        self._publish_state()

    def _active_ball_count(self, color: str | None = None) -> int:
        return sum(
            1 for r in self.auto.targets.values()
            if r.phase not in {"robot_completed", "human_completed", "missed"} and (color is None or r.color == color)
        )

    def _spawn_one_random_ball(self, x_override: float | None = None) -> None:
        n_r = self._active_ball_count("red")
        n_b = self._active_ball_count("blue")
        cands = ([c for c, n in (("red", n_r), ("blue", n_b)) if n < 3])
        if not cands:
            return
        self.ball_seq += 1
        color = str(self.rng.choice(cands))
        tid = f"{color[0].upper()}{self.ball_seq}"
        x = float(self.rng.uniform(0.65, 0.73)) if x_override is None else float(x_override)
        y = float(self.rng.uniform(-1.055, -0.985))
        vel = np.array([-self.belt_speed, 0.0, 0.0], float)
        self.auto.add_target(tid, color, np.array([x, y, 0.153], float), vel)

    def enqueue_cmd(self, cmd: dict[str, Any]) -> None:
        with self.lock:
            self.cmd_queue.append(cmd)

    def _process_cmds(self) -> None:
        with self.lock:
            cmds = list(self.cmd_queue)
            self.cmd_queue.clear()
        for cmd in cmds:
            ctype = cmd.get("type")
            if ctype == "hand_target":
                self.human_target_wp = np.array([
                    float(np.clip(cmd.get("x", self.human_target_wp[0]), -0.18, 0.78)),
                    float(np.clip(cmd.get("y", self.human_target_wp[1]), -1.52, -0.78)),
                    float(np.clip(cmd.get("z", self.human_target_wp[2]), 0.14, 0.56)),
                ], float)
                self.human_turbo = bool(cmd.get("turbo", False))
            elif ctype == "hand_delta":
                self.human_target_wp[0] = float(np.clip(self.human_target_wp[0] + float(cmd.get("dx", 0.0)), -0.18, 0.78))
                self.human_target_wp[1] = float(np.clip(self.human_target_wp[1] + float(cmd.get("dy", 0.0)), -1.52, -0.78))
                self.human_target_wp[2] = float(np.clip(self.human_target_wp[2] + float(cmd.get("dz", 0.0)), 0.14, 0.56))
            elif ctype == "toggle_grasp":
                self._toggle_grasp()
            elif ctype == "accept_offer":
                for tid, rec in self.auto.targets.items():
                    if rec.phase == "offer_pending":
                        if self.auto.human_accept(tid, self.t, self.human_available):
                            self._log_event(f"接受 {tid} 球委派 → human_reserved", "good")
                        break
            elif ctype == "reject_offer":
                for tid, rec in self.auto.targets.items():
                    if rec.phase == "offer_pending":
                        self.auto.human_reject(tid, self.t, reason="user_rejected")
                        self._log_event(f"拒绝 {tid} 球委派 → 回归机械臂", "info")
                        break
            elif ctype == "post_grasp_cancel":
                self._cancel_grasp()
            elif ctype == "operator_reset_alarm":
                for tid, rec in self.auto.targets.items():
                    if rec.phase == "quarantine_alarm_hold":
                        if self.auto.operator_reset_alarm(tid, self.t, self.human_wp, release_confirmed=True, remove_object=False):
                            self._log_event(f"报警态复位成功！{tid} 球回归机械臂", "good")
                        else:
                            self._log_event("复位被拒：请先将人手撤离至 ≥0.14 m 外", "danger")
                        break
            elif ctype == "toggle_tool":
                self.human_available = not self.human_available
                self._log_event("切换为【手持橙色工具忙碌】" if not self.human_available else "放下工具，恢复【空手可用】", "warn" if not self.human_available else "info")
            elif ctype == "toggle_prohibit":
                self.prohibit_delegation = not self.prohibit_delegation
                self.directive_version += 1
                self.cache_refill_until_t = self.t + 0.55
                self.flt.reset()
                self.rsas.on_directive_change(self.directive_version, prohibit_delegation=self.prohibit_delegation)
                s = self.auto.apply_directive_change(
                    new_directive_version=self.directive_version,
                    prohibit_delegation=self.prohibit_delegation,
                    t=self.t,
                    human_available=self.human_available,
                )
                self._log_event(
                    f"指令 v{self.directive_version}：{'禁止委派' if self.prohibit_delegation else '允许委派'} (撤销={s['offers_revoked']+s['reservations_revoked']})",
                    "warn" if self.prohibit_delegation else "good",
                )
            elif ctype == "set_mode":
                m = str(cmd.get("mode", "full"))
                if m in {"full", "fast_only", "no_rl"}:
                    self.mode = m
                    self._log_event(f"切换模式 → {m}", "info")
            elif ctype == "set_belt_speed":
                self.belt_speed = float(np.clip(cmd.get("speed", 0.025), 0.0, 0.075))
                for rec in self.auto.targets.values():
                    if rec.phase in {"on_table", "offer_pending", "human_reserved"}:
                        rec.velocity = np.array([-self.belt_speed, 0.0, 0.0], float)
            elif ctype == "toggle_noise":
                self.sensor_noise_enabled = not self.sensor_noise_enabled
            elif ctype == "toggle_auto_accept":
                self.auto_accept_offer = not self.auto_accept_offer
            elif ctype == "toggle_pause":
                self.paused = not self.paused
            elif ctype == "respawn":
                self._spawn_one_random_ball(x_override=float(self.rng.uniform(0.64, 0.72)))
                self._log_event("传送带入口随机投放一颗新球", "info")
            elif ctype == "reset":
                self.reset()

    def _toggle_grasp(self) -> None:
        if self.human_holding_tid is not None:
            self._cancel_grasp()
            return
        if not self.human_available:
            self._log_event("正手持工具，请先按 T 放下工具", "warn")
            return
        best_tid, best_d = None, 999.0
        for tid, rec in self.auto.targets.items():
            if rec.phase in {"on_table", "offer_pending", "human_reserved"}:
                d = float(np.linalg.norm(self.human_wp - rec.position))
                if d < best_d:
                    best_d, best_tid = d, tid
        if best_tid is not None and best_d <= 0.13:
            old_r = self.auto.human_grasp_radius_m
            self.auto.human_grasp_radius_m = 0.13
            ok = self.auto.human_try_attach(best_tid, self.t, self.human_wp, True, allow_unsolicited=True)
            self.auto.human_grasp_radius_m = old_r
            if ok:
                self.human_holding_tid = best_tid
                self._log_event(f"抓起 {best_tid} 球！移至绿色放置区投放或按 X 隔离", "good")

    def _cancel_grasp(self) -> None:
        if self.human_holding_tid is not None:
            tid = self.human_holding_tid
            if self.auto.human_cancel(tid, self.t, reason="user_post_grasp_abort"):
                self.human_holding_tid = None
                self._log_event(f"抓后取消 {tid} 球 → RSAS 隔离态！请撤手 ≥0.14 m", "danger")

    def step_once(self) -> None:
        self._process_cmds()
        tl = omni.timeline.get_timeline_interface()
        if self.paused or not tl.is_playing():
            app.update()
            self._publish_state()
            return

        rcfg, tcfg, self_cfg = self.cfg["robot"], self.cfg["task"], self.cfg["robot"]["self_collision"]

        # Move human hand smoothly
        max_h_spd = 1.05 if self.human_turbo else 0.55
        diff_w = self.human_target_wp - self.human_wp
        dist_w = float(np.linalg.norm(diff_w))
        move = (diff_w / dist_w * min(dist_w, max_h_spd * self.dt)) if dist_w > 1e-6 else np.zeros(3)
        self.human_vel = move / self.dt
        self.human_wp = self.human_wp + move
        h_pos = self.human_wp - self.workpoint_offset

        # Update Isaac Sim HumanArm & ToolProp visuals
        self.hand_prim.set_world_poses(positions=np.array([h_pos], dtype=np.float32))
        tool_pos = self.human_wp + np.array([0.0, 0.04, 0.03]) if not self.human_available else np.array([0.42, -1.36, -5.0])
        self.tool_prim.set_world_poses(positions=np.array([tool_pos], dtype=np.float32))

        if self.sensor_noise_enabled:
            obs_h_pos = h_pos + self.rng.normal(0.0, 0.03, 3)
            obs_h_vel = self.human_vel + self.rng.normal(0.0, 0.05, 3)
        else:
            obs_h_pos, obs_h_vel = h_pos, self.human_vel
        obs_h_wp = obs_h_pos + self.workpoint_offset

        true_obs = ObstacleState(h_pos, self.human_vel, self.h_radius, self.h_length, self.h_axis)
        sens_obs = ObstacleState(obs_h_pos, obs_h_vel, self.h_radius, self.h_length, self.h_axis)
        self.hist_t.append(self.t)
        self.hist_hc.append(obs_h_pos.copy())
        self.hist_wp.append(obs_h_wp.copy())

        for tid, rec in self.auto.targets.items():
            if rec.phase == "offer_pending" and self.auto_accept_offer and self.human_available and not self.prohibit_delegation:
                if self.auto.human_accept(tid, self.t, True):
                    self._log_event(f"自动接受 {tid} 球委派", "good")
            if rec.phase == "human_reserved" and self.human_holding_tid is None:
                if self.auto.human_try_attach(tid, self.t, self.human_wp, self.human_available, allow_unsolicited=False):
                    self.human_holding_tid = tid
                    self._log_event(f"人手接管抓起 {tid} 球！", "good")

        if self.carried_tid is None:
            avail = self.auto.available_robot_targets()
            if self.active_tid is not None:
                rc = self.auto.targets.get(self.active_tid)
                if rc is None or rc.owner != "robot" or rc.phase != "on_table":
                    self.active_tid = None
            if self.active_tid is None and avail:
                avail_sorted = sorted(avail, key=lambda r: (float(r.position[0]), float(np.linalg.norm(r.position - self.ee))))
                self.active_tid = avail_sorted[0].target_id
                self.auto.bump_epoch_on_rebind(self.active_tid, self.t)
                if self.stage in {"search", "waiting_after_delegation"}:
                    self.stage = "pre_grasp"

        still_p = []
        for arr_t, prop in self.pending_props:
            if self.t >= arr_t - 1e-9:
                self.latest_prop = prop
            else:
                still_p.append((arr_t, prop))
        self.pending_props = still_p

        if self.mode != "fast_only" and self.t >= self.next_slow_t - 1e-9:
            cur_rec = self.auto.targets.get(self.active_tid) if self.active_tid else None
            cur_ep = cur_rec.epoch_id if cur_rec else -1
            t_pos = cur_rec.position if cur_rec is not None else self.reset_position
            o_recs = [r for k, r in self.auto.targets.items() if k != self.active_tid and r.phase in {"on_table", "human_reserved"}]
            o_recs.sort(key=lambda r: float(r.position[0]))
            o_pos = o_recs[0].position if o_recs else None
            red_pos = t_pos if (cur_rec is None or cur_rec.color == "red") else (o_pos if o_pos is not None else np.array([0.5, -1.0, 0.153]))
            blue_pos = o_pos if (cur_rec is None or cur_rec.color == "red") else t_pos
            if blue_pos is None:
                blue_pos = np.array([0.65, -1.0, 0.153])
            slow_tid = None if cur_rec is None else ("red" if cur_rec.color == "red" else "blue")
            feats = _compute_causal_feats_from_history(list(self.hist_t), list(self.hist_wp), t_pos, o_pos, self.ee, horizon_s=0.8)
            obs_row = _build_obs_row_for_slow_model(
                list(self.hist_t), list(self.hist_hc), red_pos, blue_pos, slow_tid, self.ee,
                has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                carrying=(self.carried_tid is not None), human_available=self.human_available,
                target_owner=(cur_rec.owner if cur_rec else "none"),
            )
            s18 = extract_causal_state_18d(obs_row)[None, :]
            probs = predict_ensemble_proba(self.slow_bundle, s18, None)[0]
            fout = self.flt.step(
                probs, target_id=self.active_tid, target_owner=(cur_rec.owner if cur_rec else "none"),
                human_available=self.human_available, carrying_confirmed=(self.carried_tid is not None),
                has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                approach_speed=feats["approach_speed"], path_efficiency=feats["path_efficiency"],
            )
            raw_act = fout.filtered_action
            conf = float(fout.belief[LABEL_TO_IDX[raw_act]])
            ent = float(fout.entropy_norm)
            self.last_probs = [round(float(x), 4) for x in fout.belief]
            self.last_conf, self.last_ent = conf, ent
            prop = SemanticProposal(
                raw_action=raw_act, confidence=conf, entropy=ent, result_time_s=self.t,
                target_id=self.active_tid, epoch_id=cur_ep,
                reliability=0.92 if not self.sensor_noise_enabled else 0.72,
                abstained=False, directive_version=self.directive_version,
            )
            self.pending_props.append((self.t + 0.16, prop))
            self.next_slow_t = self.t + 0.16

        cur_rec = self.auto.targets.get(self.active_tid) if self.active_tid else None
        if self.mode == "fast_only":
            auth_act = "carry_to_place" if self.carried_tid else ("continue_robot_grasp" if (cur_rec and cur_rec.phase == "on_table") else "wait_for_target")
            self.last_auth_act, self.last_auth_reason, self.last_streak = auth_act, "fast_only", 0
        else:
            prop_use = self.latest_prop or SemanticProposal(
                raw_action="continue_robot_grasp", confidence=0.9, entropy=0.2, result_time_s=self.t,
                target_id=self.active_tid, epoch_id=(cur_rec.epoch_id if cur_rec else 1), directive_version=self.directive_version,
            )
            dec = self.rsas.authorize(
                proposal=prop_use, now_s=self.t, current_target_id=self.active_tid,
                current_epoch_id=(cur_rec.epoch_id if cur_rec else -1),
                target_owner=(cur_rec.owner if cur_rec else "none"),
                target_phase=(cur_rec.phase if cur_rec else "missed"),
                carrying_confirmed=(self.carried_tid is not None), human_available=self.human_available,
                current_directive_version=self.directive_version, cache_refilling=(self.t < self.cache_refill_until_t),
            )
            auth_act = dec.authorized_action
            self.last_auth_act, self.last_auth_reason, self.last_streak = auth_act, dec.reason, dec.confirm_streak
            if auth_act == "delegate_to_human" and self.active_tid is not None:
                if self.auto.propose_delegation(self.active_tid, self.t, self.human_available, directive_version=self.directive_version):
                    self._log_event(f"RSAS 授权委派 {self.active_tid} 球！(按 Y 接受 / N 拒绝)", "good")
                    self.stage = "waiting_after_delegation"

        desired_delta = np.zeros(3, float)
        goal_pos = self.reset_position.copy()
        hold_tid: str | None = None
        u_max = float(self.safety_cfg.max_action_norm)

        if self.carried_tid is not None:
            self.stage = "place"
            goal_pos = self.place_position.copy()
            vec = goal_pos - self.ee
            dist = float(np.linalg.norm(vec))
            if float(np.linalg.norm(vec[:2])) <= 0.045 and abs(float(vec[2])) <= 0.040:
                self.auto.robot_complete(self.carried_tid, self.t, place_pos=self.place_position)
                self.robot_done_total += 1
                self._log_event(f"机械臂投放 {self.carried_tid} 球完成！", "good")
                self.carried_tid = None
                self.active_tid = None
                self.stage = "reset"
            else:
                desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
        elif auth_act in {"wait_for_target", "delegate_to_human"} or self.active_tid is None:
            goal_pos = self.reset_position.copy()
            vec = goal_pos - self.ee
            dist = float(np.linalg.norm(vec))
            if dist > float(rcfg["wait_pose_tolerance_m"]):
                desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
        elif self.stage == "reset":
            goal_pos = self.reset_position.copy()
            vec = goal_pos - self.ee
            dist = float(np.linalg.norm(vec))
            if dist <= float(tcfg["reset_tolerance_m"]):
                self.stage = "search"
            else:
                desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
        else:
            rec = self.auto.targets[self.active_tid]
            if self.stage not in {"pre_grasp", "descend"}:
                self.stage = "pre_grasp"
            if self.stage == "pre_grasp":
                goal_pos = rec.position + rec.velocity * 0.35 + self.pre_grasp_offset
                vec = goal_pos - self.ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                    self.stage = "descend"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
            if self.stage == "descend":
                hold_tid = self.active_tid
                goal_pos = rec.position + self.grasp_offset
                vec = goal_pos - self.ee
                dist = float(np.linalg.norm(vec))
                if (
                    dist <= float(tcfg["grasp_tolerance_m"])
                    and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"])
                    and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"])
                ):
                    if self.auto.robot_attach(self.active_tid, self.t):
                        self.carried_tid = self.active_tid
                        self.stage = "place"
                        self._log_event(f"机械臂抓起 {self.carried_tid} 球", "info")
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)

        if self.mode != "no_rl" and self.stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
            cur_clr = self.shield.robot_human_clearance(self.ik, self.q, sens_obs)
            c_pt = PredictiveSafetyShield._closest_point_on_capsule(self.ee, obs_h_pos, sens_obs.length, sens_obs.axis)
            diff_h = self.ee - c_pt
            dn_h = float(np.linalg.norm(diff_h))
            close_spd = float(np.dot(obs_h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
            obs_rl = build_fast_rl_obs_np(
                ee_pos=self.ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=sens_obs,
                human_clearance=cur_clr, closing_speed=close_spd, stage=self.stage,
                prev_action=self.prev_res, pred_horizon_s=self.safety_cfg.prediction_horizon_s,
            )
            act_rl = self.fast_actor.predict(obs_rl)
            u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(self.fast_actor.residual_scale)
            un = float(np.linalg.norm(u_cand))
            if un > u_max:
                u_cand = u_cand * (u_max / un)
            self.prev_res = act_rl
        else:
            u_cand = desired_delta
            self.prev_res = np.zeros(3, float)

        link_pts = self.ik.link_positions(self.q)
        s_dec = self.shield.filter_cartesian(u_cand, self.ee, sens_obs, self.dt, robot_probe_points=link_pts[:-1])
        target_ee = self.ee + s_dec.safe_delta_xyz
        target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
        p_scale = float(rcfg["stage_posture_scale"].get(self.stage, 1.0))
        q_ik, _, _ = self.ik.step_ik(
            self.q, target_ee, damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
            max_joint_delta=float(rcfg["max_joint_delta_rad"]),
            posture_center=self.home_q, posture_gain=float(rcfg["ik_posture_gain"]) * p_scale,
            wrist_reg_weight=float(self_cfg["wrist_reg_weight"]),
            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
            orientation_weight=float(rcfg["ik_orientation_weight"]),
            self_soft_margin=float(self_cfg["soft_margin_m"]),
            self_hard_margin=float(self_cfg["hard_margin_m"]),
            self_repulsive_gain=float(self_cfg["repulsive_gain"]),
        )
        q_cmd, jtag, _, _ = self.shield.verify_joint_step(
            self.ik, self.q, q_ik, sens_obs, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"])
        )

        # PURE PD ACTUATOR DRIVE INSIDE PHYSX (ZERO set_dof_positions!)
        if not np.all(np.isfinite(q_cmd)):
            q_cmd = self.q.copy()
        self.robot.set_dof_position_targets([float(x) for x in q_cmd], dof_indices=self.dof_indices)
        SimulationManager.step(steps=2)  # 2 x 60Hz = 30Hz control step
        app.update()
        raw_q = self.robot.get_dof_positions(dof_indices=self.dof_indices)
        q_physx = raw_q.numpy().reshape(-1).astype(float) if raw_q is not None else self.q.copy()
        if q_physx.shape[0] != 6 or not np.all(np.isfinite(q_physx)):
            q_physx = self.q.copy()

        self.last_pd_err_rad = float(np.linalg.norm(q_physx - q_cmd))
        ee_cmd = self.ik.fk(q_cmd)
        ee_physx = self.ik.fk(q_physx)
        self.last_pd_err_mm = float(np.linalg.norm(ee_physx - ee_cmd) * 1000.0)
        self.q = q_physx
        self.ee = ee_physx

        true_h_clr = self.shield.robot_human_clearance(self.ik, self.q, true_obs)
        if true_h_clr <= 0.0:
            self.collisions += 1
        self.last_h_clr = float(true_h_clr)
        self.last_shield_tag = s_dec.intervention if jtag == "none" else f"{s_dec.intervention}+{jtag}"
        self.last_retreat = bool(s_dec.retreat_active)

        vel = (self.ee - self.prev_ee) / self.dt
        acc = (vel - self.prev_vel) / self.dt
        if self.step_idx >= 2:
            self.last_jerk = float(np.linalg.norm((acc - self.prev_acc) / self.dt))
        self.prev_ee, self.prev_vel, self.prev_acc = self.ee.copy(), vel, acc

        prev_phases = {k: v.phase for k, v in self.auto.targets.items()}
        self.auto.tick(
            t=self.t, dt=self.dt, human_workpoint=self.human_wp, robot_ee=self.ee,
            carry_offset=self.carry_offset, conveyor_exit_x=-0.16, hold_target_id=hold_tid,
        )
        for tid, rec in self.auto.targets.items():
            old_p = prev_phases.get(tid)
            if old_p != rec.phase:
                if rec.phase == "human_completed":
                    self.human_done_total += 1
                    if self.human_holding_tid == tid:
                        self.human_holding_tid = None
                    self._log_event(f"操作员将 {tid} 球投入放置区！", "good")
                elif rec.phase == "missed":
                    self.missed_total += 1
                    self._log_event(f"{tid} 球漏抓", "warn")
                elif old_p == "human_abort_recovery" and rec.phase == "on_table":
                    self._log_event(f"人手撤离 ≥0.14 m，{tid} 球安全解除隔离！", "good")
                elif rec.phase == "quarantine_alarm_hold":
                    self._log_event("隔离超时 → 报警锁定！撤离后按 F 复位", "danger")

        # Continuous random multi-ball spawning along conveyor entry
        entry_clear = all(
            (r.position[0] < 0.56 or r.phase in {"robot_completed", "human_completed", "missed", "robot_attached", "human_attached"})
            for r in self.auto.targets.values()
        )
        if (self.t >= self.next_spawn_t and self._active_ball_count() < 5 and entry_clear) or self._active_ball_count() == 0:
            self._spawn_one_random_ball()
            self.next_spawn_t = self.t + float(self.rng.uniform(2.0, 4.4))
        if len(self.auto.targets) > 10:
            done_ids = [k for k, v in self.auto.targets.items() if v.phase in {"robot_completed", "human_completed", "missed"}]
            for k in done_ids[:-2]:
                self.auto.targets.pop(k, None)

        # Update Isaac Sim 3D ball pool (3 red + 3 blue reusable spheres)
        active_reds = [r for r in self.auto.targets.values() if r.color == "red" and r.phase not in {"robot_completed", "human_completed", "missed"}]
        active_blues = [r for r in self.auto.targets.values() if r.color == "blue" and r.phase not in {"robot_completed", "human_completed", "missed"}]
        hide_p = np.array([0.14, -1.20, -5.0], dtype=np.float32)
        for i, prim in enumerate(self.red_pool):
            pos = np.asarray(active_reds[i].position, dtype=np.float32) if i < len(active_reds) else hide_p
            prim.set_world_poses(positions=np.array([pos], dtype=np.float32))
        for i, prim in enumerate(self.blue_pool):
            pos = np.asarray(active_blues[i].position, dtype=np.float32) if i < len(active_blues) else hide_p
            prim.set_world_poses(positions=np.array([pos], dtype=np.float32))

        self.t += self.dt
        self.step_idx += 1
        self._publish_state()

    def _publish_state(self) -> None:
        links = [[round(float(c), 4) for c in pt] for pt in self.ik.link_positions(self.q)]
        half_l = 0.5 * self.h_length
        h_p0 = (self.human_wp - self.workpoint_offset - self.h_axis * half_l).tolist()
        h_p1 = (self.human_wp - self.workpoint_offset + self.h_axis * half_l).tolist()
        targets = {
            tid: {"pos": [round(float(x), 4) for x in rec.position], "color": rec.color, "owner": rec.owner, "phase": rec.phase, "epoch": rec.epoch_id}
            for tid, rec in self.auto.targets.items()
        }
        st = {
            "t": round(self.t, 2), "mode": self.mode, "noise": self.sensor_noise_enabled,
            "auto_accept": self.auto_accept_offer, "human_available": self.human_available,
            "prohibit_delegation": self.prohibit_delegation, "directive_version": self.directive_version,
            "human_wp": [round(float(x), 4) for x in self.human_wp], "human_cap": [h_p0, h_p1],
            "links": links, "ee": [round(float(x), 4) for x in self.ee], "targets": targets,
            "probs": self.last_probs, "labels": list(CANONICAL_LABELS),
            "auth_act": self.last_auth_act, "auth_reason": self.last_auth_reason,
            "conf": round(self.last_conf, 3), "ent": round(self.last_ent, 3), "streak": self.last_streak,
            "h_clr": round(self.last_h_clr, 4), "pd_err_rad": round(self.last_pd_err_rad, 4),
            "pd_err_mm": round(self.last_pd_err_mm, 2), "shield_tag": self.last_shield_tag,
            "retreat": self.last_retreat, "jerk": round(self.last_jerk, 1),
            "collisions": self.collisions, "robot_done": self.robot_done_total,
            "human_done": self.human_done_total, "missed": self.missed_total, "events": list(self.events),
        }
        raw_bytes = json.dumps(st, ensure_ascii=False).encode("utf-8")
        with self.lock:
            self.latest_state = st
            self.latest_state_bytes = raw_bytes


def start_companion_http(ctrl: IsaacInteractiveController, port: int = 8766) -> ThreadingHTTPServer:
    html_bytes = COMPANION_HTML.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                data = html_bytes
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(data)
            elif self.path.startswith("/api/state"):
                with ctrl.lock:
                    data = ctrl.latest_state_bytes
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def do_POST(self) -> None:
            if self.path.startswith("/api/cmd"):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    ctrl.enqueue_cmd(json.loads(raw.decode("utf-8")))
                except Exception:
                    pass
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main() -> None:
    ctrl = IsaacInteractiveController()
    srv = start_companion_http(ctrl, port=8766)
    print("=" * 72)
    print("  Isaac Sim 6.0.1 Real Pure-PD Interactive Demo Running!")
    print("  Companion Control & HUD Panel -> http://127.0.0.1:8766")
    print("=" * 72, flush=True)
    try:
        while app.is_running():
            try:
                ctrl.step_once()
            except Exception as exc:
                traceback.print_exc()
                ctrl._log_event(f"运行异常已拦截恢复: {type(exc).__name__}: {exc}", "danger")
                app.update()
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("[DEMO] Ctrl+C 退出", flush=True)
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
        app.close()


if __name__ == "__main__":
    main()
