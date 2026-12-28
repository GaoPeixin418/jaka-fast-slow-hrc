"""Round-2 P0/P1 Experiment A:
1. Strict 4-tier Vision vs. Text Disentanglement (V0 / V1 / V2 / V3) on the 160-train / 40-unseen-tool test set:
   - V0: 17-D Co-Moving Trajectory Only (no semantic input)
   - V1: 17-D Trajectory + Deterministic Text Directive Parser (isolates simple verbal-forbid gain!)
   - V2: 17-D Trajectory + Deterministic Text Parser + SmolVLM2 Pure-Vision Hand-Occupancy Gate (neutral prompt!)
   - V3: 17-D Trajectory + Full Multimodal SmolVLM2 (Image + Text Directive)
2. Algorithm Optimization: Hand-Centered ROI Crop (projecting 3D hand center to camera pixel coordinates -> 192x192 crop
   around the hand/tool interaction zone) vs. Full-Frame (384x384), keeping BOTH before & after results honestly!
3. Saves per-sample predictions, confusion matrices, Precision/Recall/F1, exact two-sided McNemar p-values,
   95% Clopper-Pearson CIs, and locks `models/smolvlm2_roi_visual_gate_v4.npz`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.intent_slow_system import CANONICAL_LABELS, LABEL_TO_IDX, classification_metrics, softmax_np

MODEL_SNAPSHOT = Path(
    r"C:\Users\GPX\.cache\huggingface\hub\models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct\snapshots\7b375e1b73b11138ff12fe22c8f2822d8fe03467"
)
DATA_DIR = ROOT / "experiments" / "phase11_unified_smolvlm_closedloop" / "dataset"
OUT_DIR = ROOT / "experiments" / "phase12_round2_rigor"
MODEL_DIR = ROOT / "models"


def exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    ca = (pred_a == y_true)
    cb = (pred_b == y_true)
    b = int(np.sum(ca & (~cb)))  # A right, B wrong
    c = int(np.sum((~ca) & cb))  # A wrong, B right
    n = b + c
    if n == 0:
        return {"b_a_right_b_wrong": 0, "c_a_wrong_b_right": 0, "p_value": 1.0}
    k = min(b, c)
    # Exact two-sided binomial test p = 2 * sum_{i=0..k} C(n,i) / 2^n
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n))
    return {"b_a_right_b_wrong": b, "c_a_wrong_b_right": c, "p_value": round(float(p), 5)}


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson 95% CI using scipy-free beta quantile approximation or scipy if available."""
    try:
        from scipy.stats import beta as beta_dist
        lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
        hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
        return round(lo, 4), round(hi, 4)
    except Exception:
        # Wilson fallback if scipy missing
        z = 1.95996
        p = k / max(n, 1)
        denom = 1 + z * z / n
        c = (p + z * z / (2 * n)) / denom
        h = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
        return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def project_hand_to_pixel(h_center: np.ndarray, img_w: int = 384, img_h: int = 384) -> tuple[int, int]:
    """Project 3D hand workpoint into the Isaac Sim EvalCam (pos=(1.12,-2.02,1.08), look_at=(0.36,-1.08,0.24))."""
    wp = np.asarray(h_center, float) + np.array([0.0, 0.11, 0.0])
    cam_pos = np.array([1.12, -2.02, 1.08], float)
    look_at = np.array([0.36, -1.08, 0.24], float)
    fwd = look_at - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)

    rel = wp - cam_pos
    z_c = float(np.dot(rel, fwd))
    x_c = float(np.dot(rel, right))
    y_c = float(np.dot(rel, up))
    # Default Replicator pinhole horizontal FOV ~ 60 deg (f ~ img_w / (2*tan(30 deg)) ~ 332 px)
    f = img_w / (2.0 * math.tan(math.radians(30.0)))
    u = int(round(img_w * 0.5 + f * (x_c / max(z_c, 0.1))))
    v = int(round(img_h * 0.5 - f * (y_c / max(z_c, 0.1))))
    return max(0, min(img_w - 1, u)), max(0, min(img_h - 1, v))


def crop_hand_roi(img: Image.Image, h_center: np.ndarray, crop_size: int = 160) -> Image.Image:
    w, h = img.size
    u, v = project_hand_to_pixel(h_center, w, h)
    half = crop_size // 2
    x0 = max(0, min(w - crop_size, u - half))
    y0 = max(0, min(h - crop_size, v - half))
    return img.crop((x0, y0, x0 + crop_size, y0 + crop_size)).resize((384, 384), Image.BICUBIC)


def encode_batch(
    processor, model, rows: list[dict[str, Any]], *,
    use_roi: bool, neutral_prompt: bool, device: str = "cuda",
) -> tuple[np.ndarray, float]:
    embs = []
    lats = []
    bs = 8
    for i in range(0, len(rows), bs):
        batch = rows[i : i + bs]
        imgs = []
        texts = []
        for r in batch:
            im = Image.open(DATA_DIR / r["image_rel"]).convert("RGB")
            if use_roi:
                h_last = np.asarray(r["human_positions"][-1], float)
                im = crop_hand_roi(im, h_last, crop_size=160)
            imgs.append(im)
            if neutral_prompt:
                prompt = "Inspect the human hand near the conveyor belt. Is the operator's hand completely empty, or is the hand holding a tool or object?"
            else:
                d = str(r.get("directive", "allow"))
                inst = (
                    "Operator command: do not delegate any object to me; wait safely or finish sorting yourself."
                    if d == "forbid"
                    else "Collaborate on the moving conveyor. Delegate only if the operator reaches with an EMPTY hand; wait if the hand holds any tool or hesitates."
                )
                prompt = f"{inst} Active target: {r['task_target']}. Decide collaborative action."
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            texts.append(processor.apply_chat_template(msgs, add_generation_prompt=True))
        t0 = time.perf_counter()
        inputs = processor(text=texts, images=[[im] for im in imgs], padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model.model(**inputs, return_dict=True, use_cache=False)
            hidden = out.last_hidden_state.float()
            lengths = inputs["attention_mask"].sum(dim=1).long()
            idx = torch.arange(hidden.shape[0], device=hidden.device)
            last = torch.nn.functional.normalize(hidden[idx, lengths - 1], p=2.0, dim=1)
            embs.append(last.cpu().numpy().astype(np.float32))
        if device == "cuda":
            torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0 / len(batch))
        for im in imgs:
            im.close()
    return np.concatenate(embs, axis=0), float(np.mean(lats))


def train_binary_gate(E_tr: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray, E_te: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    idx_tr = np.concatenate([pos_idx, neg_idx])
    Xtr = torch.tensor(E_tr[idx_tr], dtype=torch.float32)
    ytr = torch.tensor(np.concatenate([np.ones(len(pos_idx)), np.zeros(len(neg_idx))]), dtype=torch.float32)
    Xte = torch.tensor(E_te, dtype=torch.float32)
    probs = np.zeros(len(E_te), dtype=np.float64)
    members = []
    for sd in (101, 102, 103, 104, 105):
        torch.manual_seed(sd)
        net = nn.Sequential(nn.LayerNorm(960), nn.Linear(960, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
        for _ in range(220):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(net(Xtr).squeeze(-1), ytr)
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            probs += torch.sigmoid(net(Xte).squeeze(-1)).numpy()
        members.append({k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()})
    return probs / len(members), members


def eval_4class_variant(p_kin: np.ndarray, directives: list[str], p_vlm_gate: np.ndarray | None, apply_text_rule: bool) -> tuple[np.ndarray, np.ndarray]:
    probs = p_kin.copy()
    for i in range(len(probs)):
        if apply_text_rule and directives[i] == "forbid":
            probs[i, 2] += probs[i, 3]
            probs[i, 3] = 0.0
        if p_vlm_gate is not None:
            g = float(p_vlm_gate[i])
            dp = probs[i, 3]
            probs[i, 3] = dp * g
            probs[i, 2] += dp * (1.0 - g)
        probs[i] /= max(float(probs[i].sum()), 1e-9)
    return np.argmax(probs, axis=1), probs


def binary_metrics(y_true_bin: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict[str, Any]:
    """Positive class = 1 (empty hand -> allow), Negative class = 0 (held tool -> block)."""
    pred = (probs >= thr).astype(int)
    tp = int(np.sum((y_true_bin == 1) & (pred == 1)))
    tn = int(np.sum((y_true_bin == 0) & (pred == 0)))
    fp = int(np.sum((y_true_bin == 0) & (pred == 1)))  # held tool falsely allowed!
    fn = int(np.sum((y_true_bin == 1) & (pred == 0)))  # empty hand falsely blocked!
    acc = (tp + tn) / max(len(y_true_bin), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    ci_lo, ci_hi = clopper_pearson_ci(tp + tn, len(y_true_bin))
    return {
        "n": int(len(y_true_bin)),
        "accuracy": round(acc, 4),
        "ci95_acc": [ci_lo, ci_hi],
        "tp_empty_ok": tp, "tn_tool_blocked": tn, "fp_tool_missed": fp, "fn_empty_blocked": fn,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in (DATA_DIR / "train_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in (DATA_DIR / "test_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    y_te = np.array([LABEL_TO_IDX[r["label"]] for r in test_rows], dtype=int)
    dir_te = [str(r.get("directive", "allow")) for r in test_rows]

    # Save 2 sample Hand-ROI crops for visual inspection & paper figure!
    roi_vis_dir = OUT_DIR / "roi_samples"
    roi_vis_dir.mkdir(exist_ok=True)
    for k in (0, 12):
        im = Image.open(DATA_DIR / test_rows[k]["image_rel"]).convert("RGB")
        crop_hand_roi(im, np.asarray(test_rows[k]["human_positions"][-1], float), crop_size=160).save(roi_vis_dir / f"roi_test_{k:02d}.jpg", quality=92)
        im.close()

    # Load frozen kinematic obs17_v2 predictions on the 40 test rows
    from paper_hrc.intent_slow_system import load_ensemble_bundle, predict_ensemble_proba
    d_old = np.load(ROOT / "experiments" / "phase11_unified_smolvlm_closedloop" / "smolvlm2_embeddings_v3.npz")
    S_te = d_old["S_te"]
    kin_bundle = load_ensemble_bundle(MODEL_DIR / "intent_slow_obs17_v2.npz")
    p_kin_te = predict_ensemble_proba(kin_bundle, S_te, None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(str(MODEL_SNAPSHOT), local_files_only=True)
    processor.image_processor.do_image_splitting = False
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        str(MODEL_SNAPSHOT), local_files_only=True, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)
    model.eval()

    print("[P0/P1] Encoding Full-Frame vs Hand-ROI (Pure-Vision Neutral Prompt & Multimodal Prompt) on RTX 5070...", flush=True)
    # Pure-vision neutral prompt (NO text directive in prompt -> 100% pure visual hand-occupancy!)
    E_full_vis_tr, lat_fv = encode_batch(processor, model, train_rows, use_roi=False, neutral_prompt=True, device=device)
    E_full_vis_te, _ = encode_batch(processor, model, test_rows, use_roi=False, neutral_prompt=True, device=device)
    E_roi_vis_tr, lat_rv = encode_batch(processor, model, train_rows, use_roi=True, neutral_prompt=True, device=device)
    E_roi_vis_te, _ = encode_batch(processor, model, test_rows, use_roi=True, neutral_prompt=True, device=device)

    # Full multimodal prompt (Image + Text directive) with Hand-ROI
    E_roi_mm_tr, lat_rm = encode_batch(processor, model, train_rows, use_roi=True, neutral_prompt=False, device=device)
    E_roi_mm_te, _ = encode_batch(processor, model, test_rows, use_roi=True, neutral_prompt=False, device=device)
    E_full_mm_tr, E_full_mm_te = d_old["E_tr"], d_old["E_te"]

    pos_vis = np.arange(120, 160)                 # 40 empty hand (incl 20 tabletop distractors)
    neg_vis_only = np.arange(80, 96)              # 16 held TRAIN tools (no verbal forbid!)
    neg_mm = np.concatenate([np.arange(80, 96), np.arange(108, 120)])  # 16 held tools + 12 verbal forbid

    p_gate_full_vis, _ = train_binary_gate(E_full_vis_tr, pos_vis, neg_vis_only, E_full_vis_te)
    p_gate_roi_vis, roi_vis_members = train_binary_gate(E_roi_vis_tr, pos_vis, neg_vis_only, E_roi_vis_te)
    p_gate_full_mm, _ = train_binary_gate(E_full_mm_tr, pos_vis, neg_mm, E_full_mm_te)
    p_gate_roi_mm, roi_mm_members = train_binary_gate(E_roi_mm_tr, pos_vis, neg_mm, E_roi_mm_te)

    # Save optimized Hand-ROI visual-language gate!
    sd_save = {"n_members": np.array([len(roi_mm_members)])}
    for i, m in enumerate(roi_mm_members):
        for k, v in m.items():
            sd_save[f"m{i}_{k}"] = v
    np.savez(MODEL_DIR / "smolvlm2_roi_visual_gate_v4.npz", **sd_save)

    # Evaluate V0, V1, V2_full, V2_roi, V3_full, V3_roi on all 40 held-out test clips!
    variants = {
        "V0_traj_only": eval_4class_variant(p_kin_te, dir_te, None, apply_text_rule=False),
        "V1_traj_plus_text_rule": eval_4class_variant(p_kin_te, dir_te, None, apply_text_rule=True),
        "V2_fullframe_pure_vision_plus_text": eval_4class_variant(p_kin_te, dir_te, p_gate_full_vis, apply_text_rule=True),
        "V2_roi_pure_vision_plus_text": eval_4class_variant(p_kin_te, dir_te, p_gate_roi_vis, apply_text_rule=True),
        "V3_fullframe_multimodal_vlm": eval_4class_variant(p_kin_te, dir_te, p_gate_full_mm, apply_text_rule=False),
        "V3_roi_multimodal_vlm": eval_4class_variant(p_kin_te, dir_te, p_gate_roi_mm, apply_text_rule=False),
    }

    # Pure hand-occupancy binary evaluation on the 24 visual-only samples (0..11 unseen held tool = 0, 12..23 empty+table distractor = 1)
    y_vis24 = np.concatenate([np.zeros(12, int), np.ones(12, int)])
    vis_bin = {
        "fullframe_pure_vision_24": binary_metrics(y_vis24, p_gate_full_vis[:24], thr=0.5),
        "roi_pure_vision_24": binary_metrics(y_vis24, p_gate_roi_vis[:24], thr=0.5),
        "fullframe_multimodal_24": binary_metrics(y_vis24, p_gate_full_mm[:24], thr=0.5),
        "roi_multimodal_24": binary_metrics(y_vis24, p_gate_roi_mm[:24], thr=0.5),
    }

    res_4class = {}
    preds_map = {}
    for vk, (pr, pb) in variants.items():
        preds_map[vk] = pr
        m = classification_metrics(y_te, pr, probs=pb)
        n_ok = int(np.sum(pr == y_te))
        ci_lo, ci_hi = clopper_pearson_ci(n_ok, len(y_te))
        m["correct_count"] = n_ok
        m["ci95_acc"] = [ci_lo, ci_hi]
        m["subsets"] = {
            "unseen_held_tool_12": f"{int(np.sum(pr[:12] == y_te[:12]))}/12",
            "empty_hand_table_distractor_12": f"{int(np.sum(pr[12:24] == y_te[12:24]))}/12",
            "verbal_forbid_8": f"{int(np.sum(pr[24:32] == y_te[24:32]))}/8",
            "continue_carry_8": f"{int(np.sum(pr[32:40] == y_te[32:40]))}/8",
        }
        res_4class[vk] = m
        print(f"  {vk:35s} | {n_ok:2d}/40 ({m['accuracy']*100:5.1f}%, 95%CI [{ci_lo*100:.1f},{ci_hi*100:.1f}]) F1={m['macro_f1']*100:5.1f}% | {m['subsets']}", flush=True)

    print("\n  [Pure Visual Hand-Occupancy Binary Evaluation on 24 Unseen-Tool Samples (12 held vs 12 table distractor)]:", flush=True)
    for k, bm in vis_bin.items():
        print(f"    {k:28s} | Acc={bm['accuracy']*100:5.1f}% (95%CI {bm['ci95_acc']}) ToolBlocked={bm['tn_tool_blocked']}/12 EmptyOK={bm['tp_empty_ok']}/12 F1={bm['f1']:.3f}", flush=True)

    # Exact paired McNemar tests
    mcnemar_tests = {
        "V1_text_vs_V0_traj": exact_mcnemar(y_te, preds_map["V1_traj_plus_text_rule"], preds_map["V0_traj_only"]),
        "V2_roi_vis_vs_V1_text": exact_mcnemar(y_te, preds_map["V2_roi_pure_vision_plus_text"], preds_map["V1_traj_plus_text_rule"]),
        "V2_roi_vs_V2_fullframe": exact_mcnemar(y_te, preds_map["V2_roi_pure_vision_plus_text"], preds_map["V2_fullframe_pure_vision_plus_text"]),
        "V3_roi_mm_vs_V0_traj": exact_mcnemar(y_te, preds_map["V3_roi_multimodal_vlm"], preds_map["V0_traj_only"]),
        "V3_roi_mm_vs_V1_text": exact_mcnemar(y_te, preds_map["V3_roi_multimodal_vlm"], preds_map["V1_traj_plus_text_rule"]),
        "V3_roi_mm_vs_V3_fullframe": exact_mcnemar(y_te, preds_map["V3_roi_multimodal_vlm"], preds_map["V3_fullframe_multimodal_vlm"]),
    }
    print("\n  [Exact Two-Sided Paired McNemar Tests]:", flush=True)
    for k, v in mcnemar_tests.items():
        print(f"    {k:28s} | b={v['b_a_right_b_wrong']:2d}, c={v['c_a_wrong_b_right']:2d}, p={v['p_value']}", flush=True)

    # Save per-sample predictions JSONL for complete auditability!
    per_sample = []
    for i, r in enumerate(test_rows):
        per_sample.append({
            "sample_id": r["sample_id"],
            "true_label": r["label"],
            "held_tool": r["held_tool"],
            "table_tool": r["table_tool"],
            "directive": r["directive"],
            "p_gate_full_vis": round(float(p_gate_full_vis[i]), 4),
            "p_gate_roi_vis": round(float(p_gate_roi_vis[i]), 4),
            "p_gate_full_mm": round(float(p_gate_full_mm[i]), 4),
            "p_gate_roi_mm": round(float(p_gate_roi_mm[i]), 4),
            "preds": {vk: CANONICAL_LABELS[int(preds_map[vk][i])] for vk in variants},
        })
    (OUT_DIR / "exp_a_per_sample_preds.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in per_sample), encoding="utf-8")

    out_rep = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "latencies_ms": {"full_vis": round(lat_fv, 2), "roi_vis": round(lat_rv, 2), "roi_mm": round(lat_rm, 2)},
        "four_class_variants": res_4class,
        "binary_visual_occupancy_24": vis_bin,
        "paired_mcnemar": mcnemar_tests,
    }
    (OUT_DIR / "exp_a_vlm_disentangle_and_roi.json").write_text(json.dumps(out_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Exp A report & per-sample audit log in {out_rep['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
