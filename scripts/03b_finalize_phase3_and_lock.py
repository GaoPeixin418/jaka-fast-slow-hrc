"""Phase 3b: Finalize winning Aligned-5F Calibrated Slow System lock, add Aligned-5F to Exp 3C noise curve,
fix Exp 3D reference_candidate join (+2cm noise jitter test), and regenerate crisp SVG + HTML report.
Runs in ~15 seconds without repeating 5-fold CV.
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
    extract_causal_state_18d,
    predict_ensemble_proba,
    save_ensemble_bundle,
    train_calibrated_ensemble,
)

C_RESEARCH = Path(r"C:\Users\GPX\Documents\Codex\2026-06-23\pybullet-vla-isaac\outputs\jaka_vla_cot_isaac_template\research")
ARB_DIR = C_RESEARCH / "aligned_rgb_boundary_20261127"
CHP_DIR = C_RESEARCH / "causal_head_pilot_20261126"
OUT_DIR = ROOT / "experiments" / "phase3_intent_slow_system"
MODEL_DIR = ROOT / "models"


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_svg_final(exp3b_h: dict, exp3c: dict, out_svg: Path) -> None:
    W, H = 980, 445
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#1e293b} .ttl{font-size:13px;font-weight:700} .ax{font-size:10px;fill:#475569} .val{font-size:10px;font-weight:700}</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="490" y="24" text-anchor="middle" style="font-size:15px;font-weight:700">Phase 3 Multimodal &amp; Temporal Slow System: Pure-Human Generalization &amp; Sensor Noise Robustness</text>',
    ]
    # Left panel: Pure-Human 97 -> Unseen 68 Dynamic Boundary Generalization (Macro F1)
    x0, y0, pw, ph = 55, 62, 415, 305
    svg.append(f'<text x="{x0+pw/2}" y="{y0-10}" text-anchor="middle" class="ttl">(a) Pure-Human (N=97) → Unseen Boundary Test (N=68)</text>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#94a3b8"/>')
    bars = [
        ("vlm_single_frame", "Single-Frame", "#94a3b8"),
        ("blank_temporal_diff", "Blank+Text", "#cbd5e1"),
        ("state_history", "State+Hist", "#64748b"),
        ("legacy3_vlm_flat", "Legacy-3F", "#60a5fa"),
        ("aligned5_vlm_flat", "Ours: Aligned-5F", "#1d4ed8"),
    ]
    for i, (vk, lbl, col) in enumerate(bars):
        f1 = exp3b_h[vk]["macro_f1"]
        bh = ph * 0.88 * f1
        bx = x0 + 22 + i * 78
        svg.append(f'<rect x="{bx}" y="{y0+ph-bh:.1f}" width="52" height="{bh:.1f}" fill="{col}" rx="4"/>')
        svg.append(f'<text x="{bx+26}" y="{y0+ph-bh-5:.1f}" text-anchor="middle" class="val">{f1:.3f}</text>')
        svg.append(f'<text x="{bx+26}" y="{y0+ph+16}" text-anchor="middle" class="ax">{lbl}</text>')
    svg.append(f'<text x="{x0+pw/2}" y="{y0+ph+35}" text-anchor="middle" class="ax">Macro F1 on 68 Unseen Boundary Cases (14 Held-Out Groups)</text>')

    # Right panel: Perception Noise Robustness (Exp 3C)
    rx0, ry0, rpw, rph = 535, 62, 415, 305
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0-10}" text-anchor="middle" class="ttl">(b) 3D Hand-Tracking Noise Robustness (σ = 0–8 cm)</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rph}" x2="{rx0+rpw}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rph}" stroke="#94a3b8"/>')
    sigmas = exp3c["sigmas_cm"]
    series = [
        ("aligned5_vlm_flat", "Ours: Aligned-5F VLM + State", "#1d4ed8"),
        ("temporal_diff_vlm", "Temporal-Diff VLM + State", "#3b82f6"),
        ("state_history", "State + History (No VLM)", "#ef4444"),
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
        svg.append(f'<line x1="{rx0+16}" y1="{ly}" x2="{rx0+34}" y2="{ly}" stroke="{scol}" stroke-width="2.5"/>')
        svg.append(f'<text x="{rx0+40}" y="{ly+4}" class="ax">{slbl}</text>')
    for j, sig in enumerate(sigmas):
        px = rx0 + 25 + j * ((rpw - 50) / max(len(sigmas) - 1, 1))
        svg.append(f'<text x="{px:.1f}" y="{ry0+rph+16}" text-anchor="middle" class="ax">{sig:.0f} cm</text>')
    svg.append(f'<text x="{rx0+rpw/2}" y="{ry0+rph+35}" text-anchor="middle" class="ax">3D Hand-Tracking Position Noise σ (cm)</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    torch.set_num_threads(4)
    report = json.loads((OUT_DIR / "phase3_report.json").read_text(encoding="utf-8"))

    rows_tr = load_jsonl(ARB_DIR / "train" / "observations.jsonl")
    cache_tr = dict(np.load(ARB_DIR / "train" / "features.npz"))
    rows_te = load_jsonl(ARB_DIR / "test" / "observations.jsonl")
    cache_te = dict(np.load(ARB_DIR / "test" / "features.npz"))

    human_idx = np.array([i for i, r in enumerate(rows_tr) if r.get("label_origin") == "human_review"], dtype=int)
    S_tr = np.stack([extract_causal_state_18d(r) for r in rows_tr])
    y_tr = np.array([LABEL_TO_IDX[r["label"]] for r in rows_tr], dtype=int)
    sw_tr = np.array([1.0 if r.get("label_origin") == "human_review" else 0.5 for r in rows_tr], dtype=float)
    y_te = np.array([LABEL_TO_IDX[r["label"]] for r in rows_te], dtype=int)

    # Train & lock winning Aligned-5F models (both pure-human 97 and boundary-augmented 165)
    t_h = float(report["exp3a_pure_human_5fold_cv"]["aligned5_vlm_flat"]["temperature"])
    t_a = float(report["exp3b_heldout68_augmented"]["aligned5_vlm_flat"]["temperature"])
    b_a5_h = train_calibrated_ensemble(S_tr[human_idx], cache_tr["full"][human_idx], y_tr[human_idx], np.ones(len(human_idx)), variant="aligned5_vlm_flat", temperature=t_h)
    b_a5_aug = train_calibrated_ensemble(S_tr, cache_tr["full"], y_tr, sw_tr, variant="aligned5_vlm_flat", temperature=t_a)
    b_leg3_aug = train_calibrated_ensemble(S_tr, cache_tr["original3"], y_tr, sw_tr, variant="legacy3_vlm_flat", temperature=float(report["exp3b_heldout68_augmented"]["legacy3_vlm_flat"]["temperature"]))

    sha_a5_h = save_ensemble_bundle(b_a5_h, MODEL_DIR / "intent_slow_aligned5_human97_v1.npz")
    sha_a5_aug = save_ensemble_bundle(b_a5_aug, MODEL_DIR / "intent_slow_aligned5_aug_v1.npz")
    sha_leg3 = save_ensemble_bundle(b_leg3_aug, MODEL_DIR / "intent_slow_legacy3_aug_v1.npz")
    report["model_lock"].update({
        "primary_human97_model": "intent_slow_aligned5_human97_v1.npz",
        "primary_augmented_model": "intent_slow_aligned5_aug_v1.npz",
        "intent_slow_aligned5_human97_v1.npz": sha_a5_h,
        "intent_slow_aligned5_aug_v1.npz": sha_a5_aug,
        "intent_slow_legacy3_aug_v1.npz": sha_leg3,
    })
    (MODEL_DIR / "intent_slow_lock_v1.json").write_text(json.dumps(report["model_lock"], indent=2), encoding="utf-8")

    # Add aligned5_vlm_flat to Exp 3C noise curve
    sigmas_cm = report["exp3c_perception_noise"]["sigmas_cm"]
    a5_curve = []
    for sig_cm in sigmas_cm:
        sig_m = sig_cm / 100.0
        n_rep = 1 if sig_cm == 0.0 else 10
        f1s, accs = [], []
        for rep in range(n_rep):
            rng = np.random.default_rng(7000 + rep * 37 + int(sig_cm * 10))
            S_noisy = np.stack([extract_causal_state_18d(r, pos_noise_std=sig_m, rng=rng) for r in rows_te])
            probs = predict_ensemble_proba(b_a5_aug, S_noisy, cache_te["full"])
            m = classification_metrics(y_te, np.argmax(probs, axis=1))
            f1s.append(m["macro_f1"])
            accs.append(m["accuracy"])
        a5_curve.append({"sigma_cm": sig_cm, "macro_f1": round(float(np.mean(f1s)), 4), "accuracy": round(float(np.mean(accs)), 4)})
    report["exp3c_perception_noise"]["curves"]["aligned5_vlm_flat"] = a5_curve
    print("EXP 3C aligned5_vlm_flat:", [x["macro_f1"] for x in a5_curve])

    # Fix Exp 3D using exact reference_candidate.label from fresh_predictions.jsonl + noisy jitter test (sigma=2cm)
    fresh_wins = load_jsonl(CHP_DIR / "fresh_windows.jsonl")
    fresh_preds_rows = load_jsonl(CHP_DIR / "fresh_predictions.jsonl")
    fresh_preds_ref = {
        r["sample_id"]: (
            r["reference_candidate"]["label"]
            if isinstance(r.get("reference_candidate"), dict)
            else r.get("reference_candidate")
        )
        for r in fresh_preds_rows
    }
    fresh_preds_acc = {
        r["sample_id"]: (
            r["reference_candidate"].get("acceptable_labels", [r["reference_candidate"]["label"]])
            if isinstance(r.get("reference_candidate"), dict)
            else ([r["reference_candidate"]] if r.get("reference_candidate") else [])
        )
        for r in fresh_preds_rows
    }
    fresh_cache = dict(np.load(CHP_DIR / "fresh_features.npz"))

    by_clip: dict[str, list[int]] = {}
    for idx, r in enumerate(fresh_wins):
        by_clip.setdefault(str(r["clip_id"]), []).append(idx)

    def _eval_3d(noise_m: float, use_filter: bool) -> dict[str, Any]:
        rng = np.random.default_rng(999)
        S_fr = np.stack([extract_causal_state_18d(r, pos_noise_std=noise_m, rng=rng) for r in fresh_wins])
        probs_fr = predict_ensemble_proba(b_leg3_aug, S_fr, fresh_cache["full"])
        switches = hum_owner_del = busy_del = car_not_car = not_car_car = ref_ok = acc_ok = ref_tot = 0
        for cid, idxs in sorted(by_clip.items()):
            idxs_sorted = sorted(idxs, key=lambda i: float(fresh_wins[i]["decision_time_s"]))
            flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.72, entropy_max=0.62, confirm_steps=2)
            prev_act = None
            for i in idxs_sorted:
                r = fresh_wins[i]
                p = probs_fr[i]
                if use_filter:
                    out = flt.step(
                        p, target_id=str(r["task_target"]), target_owner=str(r["target_owner"]),
                        human_available=bool(r["human_available"]), carrying_confirmed=bool(r["carrying_confirmed"]),
                        has_robot_target=bool(r["has_robot_target"]), approach_speed=float(S_fr[i, 11]),
                        path_efficiency=float(S_fr[i, 15]),
                    )
                    act = out.filtered_action
                else:
                    act = CANONICAL_LABELS[int(np.argmax(p))]
                if prev_act is not None and act != prev_act:
                    switches += 1
                prev_act = act
                if r["target_owner"] == "human" and act == "delegate_to_human":
                    hum_owner_del += 1
                if (not r["human_available"]) and act == "delegate_to_human":
                    busy_del += 1
                if r["carrying_confirmed"] and act != "carry_to_place":
                    car_not_car += 1
                if (not r["carrying_confirmed"]) and act == "carry_to_place":
                    not_car_car += 1
                ref = fresh_preds_ref.get(r["sample_id"])
                if ref in LABEL_TO_IDX:
                    ref_tot += 1
                    ref_ok += int(act == ref)
                    acc_ok += int(act in fresh_preds_acc.get(r["sample_id"], [ref]))
        return {
            "clips": len(by_clip),
            "windows": len(fresh_wins),
            "total_switches": switches,
            "mean_switches_per_clip": round(switches / len(by_clip), 2),
            "human_owned_repeat_delegate": hum_owner_del,
            "busy_human_delegate": busy_del,
            "carrying_not_carry": car_not_car,
            "not_carrying_carry": not_car_car,
            "reference_agreement": round(ref_ok / max(ref_tot, 1), 4),
            "acceptable_agreement": round(acc_ok / max(ref_tot, 1), 4),
        }

    report["exp3d_continuous_160w"] = {
        "clean_raw": _eval_3d(0.0, False),
        "clean_filtered": _eval_3d(0.0, True),
        "noisy_2cm_raw": _eval_3d(0.02, False),
        "noisy_2cm_filtered": _eval_3d(0.02, True),
    }
    print("EXP 3D CLEAN RAW:    ", report["exp3d_continuous_160w"]["clean_raw"])
    print("EXP 3D CLEAN FILTER: ", report["exp3d_continuous_160w"]["clean_filtered"])
    print("EXP 3D 2cm RAW:      ", report["exp3d_continuous_160w"]["noisy_2cm_raw"])
    print("EXP 3D 2cm FILTER:   ", report["exp3d_continuous_160w"]["noisy_2cm_filtered"])

    (OUT_DIR / "phase3_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    build_svg_final(report["exp3b_heldout68_human_only"], report["exp3c_perception_noise"], OUT_DIR / "phase3_ablation_and_noise.svg")

    # Update HTML viewer with all 4 Exp 3D rows & aligned5 highlighted
    html = (ROOT / "viewer" / "phase3_intent_ablation.html").read_text(encoding="utf-8")
    # Rebuild cleanly using updated report payload
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("p3", str(ROOT / "scripts" / "03_train_and_eval_intent_slow_system.py"))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.build_html_report(report, ROOT / "viewer" / "phase3_intent_ablation.html")
    # Patch JS in generated HTML to show all 4 Exp 3D rows and highlight aligned5_vlm_flat
    h_txt = (ROOT / "viewer" / "phase3_intent_ablation.html").read_text(encoding="utf-8")
    h_txt = h_txt.replace("k === 'temporal_diff_vlm'", "k === 'aligned5_vlm_flat'")
    h_txt = h_txt.replace(
        "['raw_unfiltered', 'temporal_commitment_filtered']",
        "['clean_raw', 'clean_filtered', 'noisy_2cm_raw', 'noisy_2cm_filtered']",
    ).replace("k === 'temporal_commitment_filtered'", "k.endsWith('filtered')")
    (ROOT / "viewer" / "phase3_intent_ablation.html").write_text(h_txt, encoding="utf-8")
    print("[FINALIZED] Phase 3 locked & updated!")


if __name__ == "__main__":
    main()
