"""Phase 3 Offline Multimodal & Temporal Intent Ablation + Robustness Verification Suite.

Reads existing C-drive SmolVLM2-500M real-Isaac RGB feature caches READ-ONLY (never modifies C drive)
and runs 4 comprehensive experiments saved strictly under D:\\jaka_vla_paper\\:
  - Exp 3A: Strict Group-Isolated 5-Fold CV on Pure Human-Reviewed Data (N=97, 66 source groups).
  - Exp 3B: Held-Out Unseen Dynamic Boundary Generalization (N=68, 14 groups) + 18 Matched-Endpoint Pairs,
            evaluated cleanly under BOTH Human-Only (97) and Boundary-Augmented (97+68) regimes,
            with Temperature Scaling calibration (ECE before vs after).
  - Exp 3C: Realistic 3D Hand-Tracking Perception Noise Robustness Stress Test (sigma = 0..8 cm),
            directly quantifying multimodal SmolVLM RGB-temporal robustness vs State-Only degradation.
  - Exp 3D: Continuous Causal Trajectory Replay (8 unseen clips, 160 causal windows),
            quantifying TemporalCommitmentFilter jitter reduction & hard ledger violation elimination.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    LABEL_TO_IDX,
    TemporalCommitmentFilter,
    classification_metrics,
    compute_ece,
    extract_causal_state_18d,
    fit_temperature_nll,
    predict_ensemble_logits,
    predict_ensemble_proba,
    save_ensemble_bundle,
    softmax_np,
    train_calibrated_ensemble,
)

C_RESEARCH = Path(r"C:\Users\GPX\Documents\Codex\2026-06-23\pybullet-vla-isaac\outputs\jaka_vla_cot_isaac_template\research")
ARB_DIR = C_RESEARCH / "aligned_rgb_boundary_20261127"
CHP_DIR = C_RESEARCH / "causal_head_pilot_20261126"
OUT_DIR = ROOT / "experiments" / "phase3_intent_slow_system"
MODEL_DIR = ROOT / "models"


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_group_kfolds(groups: list[str], y: np.ndarray, k: int = 5) -> list[np.ndarray]:
    """Deterministic stratified-like group k-fold assignment (zero group leakage across folds)."""
    unique_g = sorted(set(groups))
    # Sort groups by (rare class presence, group size desc, name) for balanced folds
    g_to_idx: dict[str, list[int]] = {g: [] for g in unique_g}
    for i, g in enumerate(groups):
        g_to_idx[g].append(i)

    def _prio(g: str):
        ys = [int(y[i]) for i in g_to_idx[g]]
        has_carry = 1 in ys
        has_del = 3 in ys
        return (0 if has_carry else (1 if has_del else 2), -len(ys), g)

    ordered = sorted(unique_g, key=_prio)
    fold_bins: list[list[int]] = [[] for _ in range(k)]
    fold_counts = np.zeros((k, 4), dtype=int)
    for g in ordered:
        idxs = g_to_idx[g]
        g_vec = np.bincount([int(y[i]) for i in idxs], minlength=4)
        # Pick fold that minimizes max class imbalance + total size
        best_f = min(range(k), key=lambda f: (float(np.sum((fold_counts[f] + g_vec) ** 2)), len(fold_bins[f])))
        fold_bins[best_f].extend(idxs)
        fold_counts[best_f] += g_vec
    return [np.array(sorted(b), dtype=int) for b in fold_bins]


def get_emb_for_variant(cache: dict[str, np.ndarray], variant: str) -> np.ndarray | None:
    if variant == "state_history":
        return None
    if variant == "vlm_single_frame":
        return cache["full"][:, -960:]
    if variant == "blank_temporal_diff":
        return cache["blank"]
    if variant == "legacy3_vlm_flat":
        return cache["original3"]
    if variant == "aligned5_vlm_flat":
        return cache["full"]
    if variant in {"temporal_diff_vlm", "vlm_visual_only"}:
        return cache["full"]
    raise ValueError(variant)


def count_withdraw_false_delegations(rows: list[dict[str, Any]], preds: np.ndarray) -> int:
    c = 0
    for r, p in zip(rows, preds):
        beh = str(r.get("behavior", ""))
        if ("withdraw" in beh or "retreat" in beh or "osc" in beh) and CANONICAL_LABELS[int(p)] == "delegate_to_human":
            if r.get("label") != "delegate_to_human":
                c += 1
    return c


def run_group_cv_and_calibrate(
    rows: list[dict[str, Any]],
    states: np.ndarray,
    cache: dict[str, np.ndarray],
    y: np.ndarray,
    sw: np.ndarray,
    variant: str,
    folds: list[np.ndarray],
    seeds: tuple[int, ...] = (20261123, 20261124, 20261125, 20261126, 20261127),
) -> tuple[dict[str, Any], float, np.ndarray]:
    """Run strict group-isolated 5-fold CV, fit scalar temperature T on OOF logits, return metrics + T."""
    N = len(rows)
    emb = get_emb_for_variant(cache, variant)
    oof_logits = np.zeros((N, 4), dtype=np.float64)
    for val_idx in folds:
        mask = np.ones(N, dtype=bool)
        mask[val_idx] = False
        tr_idx = np.where(mask)[0]
        e_tr = None if emb is None else emb[tr_idx]
        e_va = None if emb is None else emb[val_idx]
        b = train_calibrated_ensemble(states[tr_idx], e_tr, y[tr_idx], sw[tr_idx], variant=variant, seeds=seeds)
        oof_logits[val_idx] = predict_ensemble_logits(b, states[val_idx], e_va)

    probs_raw = softmax_np(oof_logits, temperature=1.0)
    temp = fit_temperature_nll(oof_logits, y)
    probs_cal = softmax_np(oof_logits, temperature=temp)
    preds = np.argmax(probs_cal, axis=1)
    metrics = classification_metrics(y, preds, probs=probs_cal)
    metrics["ece_before_cal"] = round(compute_ece(probs_raw, y), 4)
    metrics["ece_after_cal"] = round(compute_ece(probs_cal, y), 4)
    metrics["temperature"] = round(temp, 4)
    return metrics, temp, oof_logits


def build_svg_phase3(exp3a: dict, exp3b_aug: dict, exp3c: dict, out_svg: Path) -> None:
    W, H = 980, 440
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#1e293b} .ttl{font-size:13px;font-weight:700} .ax{font-size:10px;fill:#475569} .val{font-size:10px;font-weight:700}</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="490" y="24" text-anchor="middle" style="font-size:15px;font-weight:700">Phase 3 Multimodal &amp; Temporal Intent Ablation + Perception Noise Robustness</text>',
    ]
    # Left panel: Bar chart of Held-out Boundary Macro F1 (Exp 3B augmented + Human-Only)
    x0, y0, pw, ph = 55, 58, 410, 310
    svg.append(f'<text x="{x0+pw/2}" y="{y0-8}" text-anchor="middle" class="ttl">(a) Held-Out Boundary Macro F1 (N=68, 14 Groups)</text>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#94a3b8"/>')
    variants = [
        ("vlm_single_frame", "Single-Frame"),
        ("blank_temporal_diff", "Blank+Text"),
        ("state_history", "State+Hist"),
        ("legacy3_vlm_flat", "Legacy-3F"),
        ("aligned5_vlm_flat", "Flat-5F"),
        ("temporal_diff_vlm", "Ours(T-Diff)"),
    ]
    colors = ["#94a3b8", "#cbd5e1", "#64748b", "#60a5fa", "#3b82f6", "#1d4ed8"]
    for i, ((vk, lbl), col) in enumerate(zip(variants, colors)):
        f1 = exp3b_aug[vk]["macro_f1"]
        bh = ph * 0.88 * f1
        bx = x0 + 18 + i * 64
        svg.append(f'<rect x="{bx}" y="{y0+ph-bh:.1f}" width="44" height="{bh:.1f}" fill="{col}" rx="4"/>')
        svg.append(f'<text x="{bx+22}" y="{y0+ph-bh-5:.1f}" text-anchor="middle" class="val">{f1:.3f}</text>')
        svg.append(f'<text x="{bx+22}" y="{y0+ph+16}" text-anchor="middle" class="ax">{lbl}</text>')

    # Right panel: Line chart of State Perception Noise Robustness (Exp 3C)
    rx0, ry0, rpw, rph = 535, 58, 410, 310
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0-8}" text-anchor="middle" class="ttl">(b) Perception Noise Robustness (Hand Tracking Jitter σ)</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rph}" x2="{rx0+rpw}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    sigmas = exp3c["sigmas_cm"]
    series = [
        ("temporal_diff_vlm", "Ours: Multimodal T-Diff VLM", "#1d4ed8"),
        ("state_history", "State + History (No VLM)", "#ef4444"),
        ("blank_temporal_diff", "Blank Image + Text + State", "#f59e0b"),
        ("vlm_visual_only", "VLM Visual-Only (0 State)", "#10b981"),
    ]
    for s_idx, (sk, slbl, scol) in enumerate(series):
        pts = []
        for j, sig in enumerate(sigmas):
            val = exp3c["curves"][sk][j]["macro_f1"]
            px = rx0 + 25 + j * ((rpw - 50) / max(len(sigmas) - 1, 1))
            py = ry0 + rph - (val * rph * 0.90)
            pts.append((px, py, val))
        d_str = " ".join(f"{'M' if j==0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py, _) in enumerate(pts))
        svg.append(f'<path d="{d_str}" fill="none" stroke="{scol}" stroke-width="2.5"/>')
        for px, py, val in pts:
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{scol}"/>')
        ly = ry0 + 18 + s_idx * 16
        svg.append(f'<line x1="{rx0+18}" y1="{ly}" x2="{rx0+36}" y2="{ly}" stroke="{scol}" stroke-width="2.5"/>')
        svg.append(f'<text x="{rx0+42}" y="{ly+4}" class="ax">{slbl}</text>')
    for j, sig in enumerate(sigmas):
        px = rx0 + 25 + j * ((rpw - 50) / max(len(sigmas) - 1, 1))
        svg.append(f'<text x="{px:.1f}" y="{ry0+rph+16}" text-anchor="middle" class="ax">{sig:.0f} cm</text>')
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0+rph+34}" text-anchor="middle" class="ax">3D Hand-Tracking Position Noise σ (cm)</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def build_html_report(report: dict[str, Any], out_html: Path) -> None:
    payload = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>阶段3报告：因果时序多模态意图慢系统消融与鲁棒性验证</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ background: #1e293b; padding: 14px 20px; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; }}
  h1 {{ margin: 0; font-size: 18px; }}
  .wrap {{ max-width: 1400px; margin: 0 auto; padding: 14px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 14px; }}
  h2 {{ margin: 0 0 10px; font-size: 15px; color: #93c5fd; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 6px 8px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #94a3b8; }}
  .best {{ color: #86efac; font-weight: 700; }}
  .svgbox {{ background: #fff; border-radius: 8px; padding: 8px; text-align: center; }}
  .svgbox img {{ max-width: 100%; height: auto; }}
</style>
</head>
<body>
<header>
  <h1>阶段 3：因果时空多模态协作意图慢系统（SmolVLM2-500M + 时序差分 + 温度校准 + 贝叶斯承诺度滤波）</h1>
</header>
<div class="wrap">
  <div class="card">
    <h2>总览图表（动态边界消融 + 3D 手部定位噪声鲁棒性曲线）</h2>
    <div class="svgbox"><img src="../experiments/phase3_intent_slow_system/phase3_ablation_and_noise.svg"/></div>
  </div>
  <div class="card">
    <h2>实验 3A：纯人工复核数据集（N=97，66 个独立源组严格 5 折分组交叉验证，零程序候选标签）</h2>
    <table id="t3a"></table>
  </div>
  <div class="card">
    <h2>实验 3B：未见动态边界测试集（N=68，14 独立组）与校准指标（区分纯人工训练 vs 边界增广训练）</h2>
    <table id="t3b"></table>
  </div>
  <div class="card">
    <h2>实验 3C：3D 手部感知噪声鲁棒性压力测试（Macro F1 随噪声 σ 变化，10 次随机种子均值）</h2>
    <table id="t3c"></table>
  </div>
  <div class="card">
    <h2>实验 3D：连续 8 段因果轨迹回放（160 窗口）——原始预测 vs 贝叶斯承诺度滤波 + 有界门控</h2>
    <table id="t3d"></table>
  </div>
</div>
<script>
const R = {payload};
function renderMetricsTable(elId, obj) {{
  let h = '<tr><th>模型变体</th><th>Accuracy</th><th>Macro F1</th><th>Balanced Acc</th><th>Delegate P/R/F1</th><th>ECE (校准前→后)</th><th>撤回误委派</th></tr>';
  Object.entries(obj).forEach(([k, m]) => {{
    const cls = k === 'temporal_diff_vlm' ? 'best' : '';
    const eceStr = m.ece_before_cal !== undefined ? `${{m.ece_before_cal}} → ${{m.ece_after_cal}}` : `${{m.ece}}`;
    const wd = m.withdraw_false_delegations !== undefined ? m.withdraw_false_delegations : '-';
    h += `<tr class="${{cls}}"><td>${{k}}</td><td>${{m.accuracy}}</td><td>${{m.macro_f1}}</td><td>${{m.balanced_accuracy}}</td><td>${{m.delegate_precision}} / ${{m.delegate_recall}} / ${{m.delegate_f1}}</td><td>${{eceStr}}</td><td>${{wd}}</td></tr>`;
  }});
  document.getElementById(elId).innerHTML = h;
}}
renderMetricsTable('t3a', R.exp3a_pure_human_5fold_cv);

// Exp 3B combined
let h3b = '<tr><th>训练条件</th><th>模型变体</th><th>Accuracy</th><th>Macro F1</th><th>Balanced Acc</th><th>Delegate P/R/F1</th><th>ECE</th><th>撤回误委派</th></tr>';
[['纯人工97条训练', R.exp3b_heldout68_human_only], ['人工97+对齐边界68增广', R.exp3b_heldout68_augmented]].forEach(([tag, obj]) => {{
  Object.entries(obj).forEach(([k, m]) => {{
    const cls = k === 'temporal_diff_vlm' ? 'best' : '';
    h3b += `<tr class="${{cls}}"><td>${{tag}}</td><td>${{k}}</td><td>${{m.accuracy}}</td><td>${{m.macro_f1}}</td><td>${{m.balanced_accuracy}}</td><td>${{m.delegate_precision}} / ${{m.delegate_recall}} / ${{m.delegate_f1}}</td><td>${{m.ece}}</td><td>${{m.withdraw_false_delegations}}</td></tr>`;
  }});
}});
document.getElementById('t3b').innerHTML = h3b;

// Exp 3C
const sigs = R.exp3c_perception_noise.sigmas_cm;
let h3c = '<tr><th>模型变体</th>' + sigs.map(s => `<th>σ=${{s}}cm (Macro F1)</th>`).join('') + '<th>0→8cm 衰减</th></tr>';
Object.entries(R.exp3c_perception_noise.curves).forEach(([k, arr]) => {{
  const cls = k === 'temporal_diff_vlm' ? 'best' : '';
  const drop = (arr[arr.length-1].macro_f1 - arr[0].macro_f1).toFixed(4);
  h3c += `<tr class="${{cls}}"><td>${{k}}</td>` + arr.map(x => `<td>${{x.macro_f1.toFixed(4)}}</td>`).join('') + `<td>${{drop}}</td></tr>`;
}});
document.getElementById('t3c').innerHTML = h3c;

// Exp 3D
const d3 = R.exp3d_continuous_160w;
let h3d = '<tr><th>模式</th><th>8段总动作切换(抖动)</th><th>已归人重复委派(31窗)</th><th>人忙误委派(20窗)</th><th>持物非搬运(20窗)</th><th>未持物误搬运</th><th>与参考一致率</th></tr>';
['raw_unfiltered', 'temporal_commitment_filtered'].forEach(k => {{
  const m = d3[k];
  const cls = k === 'temporal_commitment_filtered' ? 'best' : '';
  h3d += `<tr class="${{cls}}"><td>${{k}}</td><td>${{m.total_switches}}</td><td>${{m.human_owned_repeat_delegate}}</td><td>${{m.busy_human_delegate}}</td><td>${{m.carrying_not_carry}}</td><td>${{m.not_carrying_carry}}</td><td>${{(m.reference_agreement*100).toFixed(1)}}%</td></tr>`;
}});
document.getElementById('t3d').innerHTML = h3d;
</script>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load read-only C-drive datasets & precomputed SmolVLM2-500M real-Isaac embeddings
    rows_tr = load_jsonl(ARB_DIR / "train" / "observations.jsonl")
    cache_tr = dict(np.load(ARB_DIR / "train" / "features.npz"))
    rows_te = load_jsonl(ARB_DIR / "test" / "observations.jsonl")
    cache_te = dict(np.load(ARB_DIR / "test" / "features.npz"))
    rows_leg = load_jsonl(ARB_DIR / "legacy" / "observations.jsonl")
    cache_leg = dict(np.load(ARB_DIR / "legacy" / "features.npz"))

    # Separate pure human-reviewed rows (97) vs full augmented train (165)
    human_idx = np.array([i for i, r in enumerate(rows_tr) if r.get("label_origin") == "human_review"], dtype=int)
    assert len(human_idx) == 97, f"Expected 97 human rows, got {len(human_idx)}"

    S_tr = np.stack([extract_causal_state_18d(r) for r in rows_tr])
    y_tr = np.array([LABEL_TO_IDX[r["label"]] for r in rows_tr], dtype=int)
    sw_tr = np.array([1.0 if r.get("label_origin") == "human_review" else 0.5 for r in rows_tr], dtype=float)

    S_te = np.stack([extract_causal_state_18d(r) for r in rows_te])
    y_te = np.array([LABEL_TO_IDX[r["label"]] for r in rows_te], dtype=int)

    S_leg = np.stack([extract_causal_state_18d(r) for r in rows_leg])
    y_leg = np.array([LABEL_TO_IDX[r["label"]] for r in rows_leg], dtype=int)

    # Subset caches for pure human 97
    rows_h = [rows_tr[i] for i in human_idx]
    S_h = S_tr[human_idx]
    y_h = y_tr[human_idx]
    sw_h = np.ones(len(human_idx), dtype=float)
    cache_h = {k: v[human_idx] for k, v in cache_tr.items()}
    groups_h = [str(r.get("source_group", r["sample_id"])) for r in rows_h]
    folds_h = make_group_kfolds(groups_h, y_h, k=5)

    groups_all = [str(r.get("source_group", r["sample_id"])) for r in rows_tr]
    folds_all = make_group_kfolds(groups_all, y_tr, k=5)

    variants = [
        "vlm_single_frame",
        "state_history",
        "blank_temporal_diff",
        "legacy3_vlm_flat",
        "aligned5_vlm_flat",
        "temporal_diff_vlm",
        "vlm_visual_only",
    ]

    # === EXP 3A: Strict Group-Isolated 5-Fold CV on Pure Human 97 ===
    print("=== EXP 3A: PURE HUMAN 97 (5-FOLD GROUP CV) ===", flush=True)
    exp3a = {}
    temps_h = {}
    bundles_h = {}
    for var in variants:
        m_cv, temp, _ = run_group_cv_and_calibrate(rows_h, S_h, cache_h, y_h, sw_h, var, folds_h)
        exp3a[var] = m_cv
        temps_h[var] = temp
        b_full = train_calibrated_ensemble(S_h, get_emb_for_variant(cache_h, var), y_h, sw_h, variant=var, temperature=temp)
        bundles_h[var] = b_full
        print(f"  {var:20s} | acc={m_cv['accuracy']:.4f} macroF1={m_cv['macro_f1']:.4f} BA={m_cv['balanced_accuracy']:.4f} delF1={m_cv['delegate_f1']:.4f} ECE:{m_cv['ece_before_cal']:.3f}->{m_cv['ece_after_cal']:.3f} (T={temp:.2f})", flush=True)

    # === EXP 3B: Held-Out Unseen Boundary Test (N=68, 14 Groups) + 18 Matched-Endpoint Pairs ===
    print("\n=== EXP 3B-1: HELD-OUT 68 (HUMAN-ONLY 97 TRAINED) ===", flush=True)
    exp3b_human = {}
    for var in variants:
        probs = predict_ensemble_proba(bundles_h[var], S_te, get_emb_for_variant(cache_te, var))
        preds = np.argmax(probs, axis=1)
        m = classification_metrics(y_te, preds, probs=probs)
        m["withdraw_false_delegations"] = count_withdraw_false_delegations(rows_te, preds)
        exp3b_human[var] = m
        print(f"  {var:20s} | acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} delP/R={m['delegate_precision']:.2f}/{m['delegate_recall']:.2f} wd_del={m['withdraw_false_delegations']} ECE={m['ece']:.3f}", flush=True)

    print("\n=== EXP 3B-2: HELD-OUT 68 (BOUNDARY-AUGMENTED 97+68 TRAINED) ===", flush=True)
    exp3b_aug = {}
    exp3b_legacy18 = {}
    bundles_aug = {}
    for var in variants:
        m_cv_all, temp_all, _ = run_group_cv_and_calibrate(rows_tr, S_tr, cache_tr, y_tr, sw_tr, var, folds_all)
        b_aug = train_calibrated_ensemble(S_tr, get_emb_for_variant(cache_tr, var), y_tr, sw_tr, variant=var, temperature=temp_all)
        bundles_aug[var] = b_aug
        probs = predict_ensemble_proba(b_aug, S_te, get_emb_for_variant(cache_te, var))
        preds = np.argmax(probs, axis=1)
        m = classification_metrics(y_te, preds, probs=probs)
        m["withdraw_false_delegations"] = count_withdraw_false_delegations(rows_te, preds)
        m["cv5_ece_before_cal"] = m_cv_all["ece_before_cal"]
        m["cv5_ece_after_cal"] = m_cv_all["ece_after_cal"]
        m["temperature"] = round(temp_all, 4)
        exp3b_aug[var] = m

        p_leg = predict_ensemble_proba(b_aug, S_leg, get_emb_for_variant(cache_leg, var))
        ml = classification_metrics(y_leg, np.argmax(p_leg, axis=1), probs=p_leg)
        exp3b_legacy18[var] = ml
        print(f"  {var:20s} | acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} delP/R={m['delegate_precision']:.2f}/{m['delegate_recall']:.2f} wd_del={m['withdraw_false_delegations']} ECE={m['ece']:.3f} | leg18_F1={ml['macro_f1']:.3f}", flush=True)

    # Lock both our human-only and boundary-augmented Temporal-Diff VLM Slow System models!
    sha_h = save_ensemble_bundle(bundles_h["temporal_diff_vlm"], MODEL_DIR / "intent_slow_human97_v1.npz")
    sha_a = save_ensemble_bundle(bundles_aug["temporal_diff_vlm"], MODEL_DIR / "intent_slow_augmented_v1.npz")
    # Also save state-only baseline for Phase 4 closed-loop ablation!
    sha_s = save_ensemble_bundle(bundles_aug["state_history"], MODEL_DIR / "intent_slow_state_only_v1.npz")
    sha_sf = save_ensemble_bundle(bundles_aug["vlm_single_frame"], MODEL_DIR / "intent_slow_single_frame_v1.npz")

    # === EXP 3C: Perception State-Noise Robustness Stress Test (sigma = 0, 2, 4, 6, 8 cm) ===
    print("\n=== EXP 3C: 3D HAND-TRACKING NOISE ROBUSTNESS (N=68 HELD-OUT x 10 SEEDS) ===", flush=True)
    sigmas_cm = [0.0, 2.0, 4.0, 6.0, 8.0]
    noise_vars = ["temporal_diff_vlm", "state_history", "blank_temporal_diff", "vlm_visual_only"]
    curves = {v: [] for v in noise_vars}
    for sig_cm in sigmas_cm:
        sig_m = sig_cm / 100.0
        for v in noise_vars:
            f1s, accs = [], []
            n_rep = 1 if sig_cm == 0.0 else 10
            for rep in range(n_rep):
                rng = np.random.default_rng(7000 + rep * 37 + int(sig_cm * 10))
                S_noisy = np.stack([extract_causal_state_18d(r, pos_noise_std=sig_m, rng=rng) for r in rows_te])
                probs = predict_ensemble_proba(bundles_aug[v], S_noisy, get_emb_for_variant(cache_te, v))
                m = classification_metrics(y_te, np.argmax(probs, axis=1))
                f1s.append(m["macro_f1"])
                accs.append(m["accuracy"])
            curves[v].append({"sigma_cm": sig_cm, "macro_f1": round(float(np.mean(f1s)), 4), "accuracy": round(float(np.mean(accs)), 4)})
        print(f"  sigma={sig_cm:3.0f}cm | " + " | ".join(f"{v}={curves[v][-1]['macro_f1']:.4f}" for v in noise_vars), flush=True)

    # === EXP 3D: Continuous Causal Trajectory Replay (8 unseen clips, 160 windows) ===
    print("\n=== EXP 3D: CONTINUOUS CAUSAL TRAJECTORY REPLAY (8 CLIPS, 160 WINDOWS) ===", flush=True)
    # Note: fresh_features.npz has legacy 3-frame (2880-D), so we use our calibrated legacy3_vlm_flat ensemble
    # to test TemporalCommitmentFilter vs Raw predictions on exact real SmolVLM continuous embeddings!
    fresh_wins = load_jsonl(CHP_DIR / "fresh_windows.jsonl")
    fresh_cache = dict(np.load(CHP_DIR / "fresh_features.npz"))
    S_fr = np.stack([extract_causal_state_18d(r) for r in fresh_wins])
    probs_fr = predict_ensemble_proba(bundles_aug["legacy3_vlm_flat"], S_fr, fresh_cache["full"])

    # Group windows by clip_id / sample_id prefix in chronological order
    by_clip: dict[str, list[int]] = {}
    for idx, r in enumerate(fresh_wins):
        cid = str(r.get("clip_id") or r["sample_id"].split("@")[0])
        by_clip.setdefault(cid, []).append(idx)

    def _eval_replay(use_filter: bool) -> dict[str, Any]:
        switches = 0
        hum_owner_del = 0
        busy_del = 0
        car_not_car = 0
        not_car_car = 0
        ref_ok = 0
        ref_tot = 0
        for cid, idxs in sorted(by_clip.items()):
            idxs_sorted = sorted(idxs, key=lambda i: float(fresh_wins[i].get("decision_time_s", fresh_wins[i]["times_s"][-1])))
            flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.72, entropy_max=0.62, confirm_steps=2)
            prev_act = None
            for i in idxs_sorted:
                r = fresh_wins[i]
                p = probs_fr[i]
                if use_filter:
                    out = flt.step(
                        p,
                        target_id=str(r.get("task_target")),
                        target_owner=str(r.get("target_owner", "robot")),
                        human_available=bool(r.get("human_available", True)),
                        carrying_confirmed=bool(r.get("carrying_confirmed", False)),
                        has_robot_target=bool(r.get("has_robot_target", True)),
                        approach_speed=float(S_fr[i, 11]),
                        path_efficiency=float(S_fr[i, 15]),
                    )
                    act = out.filtered_action
                else:
                    act = CANONICAL_LABELS[int(np.argmax(p))]
                if prev_act is not None and act != prev_act:
                    switches += 1
                prev_act = act
                if r.get("target_owner") == "human" and act == "delegate_to_human":
                    hum_owner_del += 1
                if (not r.get("human_available", True)) and act == "delegate_to_human":
                    busy_del += 1
                if r.get("carrying_confirmed", False) and act != "carry_to_place":
                    car_not_car += 1
                if (not r.get("carrying_confirmed", False)) and act == "carry_to_place":
                    not_car_car += 1
                cand = r.get("candidate_label") or (r.get("candidate") or {}).get("label") or r.get("label")
                if cand in LABEL_TO_IDX:
                    ref_tot += 1
                    ref_ok += int(act == cand)
        return {
            "clips": len(by_clip),
            "windows": len(fresh_wins),
            "total_switches": switches,
            "mean_switches_per_clip": round(switches / max(len(by_clip), 1), 2),
            "human_owned_repeat_delegate": hum_owner_del,
            "busy_human_delegate": busy_del,
            "carrying_not_carry": car_not_car,
            "not_carrying_carry": not_car_car,
            "reference_agreement": round(ref_ok / max(ref_tot, 1), 4),
        }

    exp3d = {
        "raw_unfiltered": _eval_replay(False),
        "temporal_commitment_filtered": _eval_replay(True),
    }
    print("  RAW:     ", exp3d["raw_unfiltered"], flush=True)
    print("  FILTERED:", exp3d["temporal_commitment_filtered"], flush=True)

    # Save full structured report + lock + SVG + HTML
    model_lock = {
        "intent_slow_human97_v1.npz": sha_h,
        "intent_slow_augmented_v1.npz": sha_a,
        "intent_slow_state_only_v1.npz": sha_s,
        "intent_slow_single_frame_v1.npz": sha_sf,
    }
    (MODEL_DIR / "intent_slow_lock_v1.json").write_text(json.dumps(model_lock, indent=2), encoding="utf-8")

    report = {
        "model_lock": model_lock,
        "exp3a_pure_human_5fold_cv": exp3a,
        "exp3b_heldout68_human_only": exp3b_human,
        "exp3b_heldout68_augmented": exp3b_aug,
        "exp3b_legacy18_matched_pairs": exp3b_legacy18,
        "exp3c_perception_noise": {"sigmas_cm": sigmas_cm, "curves": curves},
        "exp3d_continuous_160w": exp3d,
    }
    (OUT_DIR / "phase3_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    build_svg_phase3(exp3a, exp3b_aug, report["exp3c_perception_noise"], OUT_DIR / "phase3_ablation_and_noise.svg")

    html_path = ROOT / "viewer" / "phase3_intent_ablation.html"
    build_html_report(report, html_path)
    (ROOT / "viewer" / "打开阶段3慢系统消融报告.cmd").write_text(
        '@echo off\r\nstart "" "%~dp0phase3_intent_ablation.html"\r\n', encoding="utf-8"
    )
    print(f"\n[DONE] Saved Phase 3 report, SVG, locked models, and viewer at {html_path}")


if __name__ == "__main__":
    main()
