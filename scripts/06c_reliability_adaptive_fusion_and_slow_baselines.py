"""Phase 6 (P0-2 + P0-4 Slow Baselines):
  1. Real Visual Degradation (motion blur + dark lighting + 45% black occlusion) on all
     1,200 RTX frames, encoded via real local SmolVLM2-500M on CUDA.
  2. True All-5-Frame Orthogonal Temporal Decomposition (Savitzky-Golay / Chebyshev basis
     using ALL 5 frames e0..e4, fixing the unused e1/e3 issue).
  3. Reliability-Aware Adaptive Multimodal Fusion + Dual-Degradation Abstention
     p(y|x) = alpha_t * p_v + (1 - alpha_t) * p_k, with online observable visual &
     kinematic quality indicators (ZERO oracle cheating).
  4. External Slow-System Baselines on exact same 48-group 5-fold CV (no oracle busy flag):
       - M3b Strong Temporal Rule
       - Pretrained ResNet-18 Pure Vision Encoder (answers "is VLM needed over CNN?")
       - GRU Multimodal Sequence Classifier
       - TCN (Causal 1-D Dilated Conv) Multimodal Classifier
       - Cross-Attention Static Multimodal Fusion
       - Fixed Concatenation Fusion (previous baseline)
       - Ours: Reliability-Aware Adaptive Multimodal Fusion (+ Abstention)
  5. Group-clustered (48-group) statistical tests + 4-regime evaluation:
       Clean | Kin-Degraded (4cm+25% drop) | Vis-Degraded (blur+dark+occl) | Dual-Degraded.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    LABEL_TO_IDX,
    extract_causal_state_18d,
)


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def make_group_folds(groups: list[str], n_folds: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    buckets = [set() for _ in range(n_folds)]
    for i, idx in enumerate(perm):
        buckets[i % n_folds].add(uniq[int(idx)])
    g_arr = np.array(groups)
    folds = []
    for f in range(n_folds):
        te_mask = np.isin(g_arr, list(buckets[f]))
        folds.append((np.where(~te_mask)[0], np.where(te_mask)[0]))
    return folds

BM_DIR = ROOT / "experiments" / "phase4_vlm_benchmark"
OUT_DIR = ROOT / "experiments" / "phase6_upgrades"
MODEL_SNAPSHOT = Path(
    r"C:\Users\GPX\.cache\huggingface\hub\models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
    r"\snapshots\7b375e1b73b11138ff12fe22c8f2822d8fe03467"
)


def build_prompt(target: str, carrying: bool) -> str:
    inst = "Collaborate safely on the moving conveyor and shared drop zone. Delegate only if the human persistently commits with an empty hand; wait if human hesitates or holds a tool."
    phase = "carrying_to_shared_drop" if carrying else "approaching_moving_target"
    return f"Task: {inst} Target: {target}. Robot phase: {phase}. Classify collaborative intent."


def degrade_rgb_image(img_rgb: np.ndarray, rng: np.random.Generator, severity: float = 1.0) -> np.ndarray:
    """Apply realistic camera degradation: motion/Gaussian blur + dark lighting + workspace occlusion."""
    arr = img_rgb.astype(np.float32)
    # 1) Gaussian blur
    k = int(2 * round(4 + 6 * severity) + 1)
    arr = cv2.GaussianBlur(arr, (k, k), sigmaX=1.5 + 5.5 * severity)
    # 2) Dark/low-contrast exposure drop
    gain = float(np.clip(1.0 - 0.68 * severity, 0.25, 1.0))
    arr = arr * gain + rng.normal(0.0, 8.0 * severity, arr.shape).astype(np.float32)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    # 3) Large random black occlusion patch over central workspace
    h, w, _ = arr.shape
    oh = int(h * (0.35 + 0.25 * severity))
    ow = int(w * (0.35 + 0.25 * severity))
    y0 = int(rng.integers(max(1, int(h * 0.12)), max(2, h - oh)))
    x0 = int(rng.integers(max(1, int(w * 0.12)), max(2, w - ow)))
    arr[y0 : y0 + oh, x0 : x0 + ow, :] = 12
    return arr


def extract_visual_quality_4d(imgs_rgb: list[np.ndarray]) -> np.ndarray:
    """Observable online image health metrics (ZERO oracle info):
      [0] log Laplacian sharpness variance (normalized)
      [1] mean luminance [0, 1]
      [2] dark/occluded pixel fraction (pixel < 25)
      [3] inter-frame mean absolute diff (motion visibility)
    """
    laps, lums, darks = [], [], []
    grays = []
    for im in imgs_rgb:
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        grays.append(g.astype(np.float32) / 255.0)
        lap_var = float(cv2.Laplacian(g, cv2.CV_64F).var())
        laps.append(math.log1p(lap_var) / 8.0)
        lums.append(float(g.mean()) / 255.0)
        darks.append(float((g < 25).mean()))
    diffs = [float(np.mean(np.abs(grays[i + 1] - grays[i]))) for i in range(len(grays) - 1)]
    return np.array([
        float(np.mean(laps)),
        float(np.mean(lums)),
        float(np.mean(darks)),
        float(np.mean(diffs)) * 20.0 if diffs else 0.0,
    ], dtype=np.float32)


def degrade_kinematics_row(row: dict[str, Any], rng: np.random.Generator, noise_std: float, drop_prob: float) -> tuple[dict[str, Any], np.ndarray]:
    """Inject 3D hand-tracking noise + frame dropout and compute observable kinematic quality 4D."""
    r = dict(row)
    r["human_available"] = True  # NO oracle busy flag!
    hp = np.asarray(row["human_positions"], dtype=float).copy()  # (5, 3)
    n_f = len(hp)
    dropped = np.zeros(n_f, dtype=bool)
    if noise_std > 0.0:
        hp = hp + rng.normal(0.0, noise_std, size=hp.shape)
    if drop_prob > 0.0:
        for i in range(n_f):
            if rng.random() < drop_prob:
                dropped[i] = True
                if i > 0:
                    hp[i] = hp[i - 1]
                elif n_f > 1:
                    hp[i] = hp[1]
    r["human_positions"] = hp.tolist()

    # Observable online kinematic health metrics (ZERO oracle info):
    drop_frac = float(np.mean(dropped))
    diffs = np.diff(hp, axis=0)
    step_norms = np.linalg.norm(diffs, axis=1)
    acc = np.diff(diffs, axis=0) if len(diffs) >= 2 else np.zeros((1, 3))
    acc_rms = float(np.sqrt(np.mean(np.sum(acc ** 2, axis=1))))
    max_spike = float(np.max(step_norms)) if len(step_norms) else 0.0
    zero_step_frac = float(np.mean(step_norms < 1e-6)) if len(step_norms) else 0.0
    q_k = np.array([drop_frac, acc_rms * 10.0, max_spike * 5.0, zero_step_frac], dtype=np.float32)
    return r, q_k


def extract_all5_orthogonal_visual(emb5: np.ndarray) -> np.ndarray:
    """TRUE All-5-Frame Orthogonal Temporal Decomposition (Savitzky-Golay / Chebyshev basis):
    Every single frame e0, e1, e2, e3, e4 contributes mathematically:
      e_cur  = e4
      e_mean = (e0 + e1 + e2 + e3 + e4) / 5
      e_vel  = (2*e4 + e3 - e1 - 2*e0) / 10           [linear causal slope across 5 frames]
      e_acc  = (2*e4 - e3 - 2*e2 - e1 + 2*e0) / 14    [quadratic curvature / hesitation]
    Returns (N, 4, 960) array.
    """
    e = emb5.reshape(-1, 5, 960).astype(np.float32)
    e_cur = e[:, 4, :]
    e_mean = np.mean(e, axis=1)
    e_vel = (2.0 * e[:, 4, :] + e[:, 3, :] - e[:, 1, :] - 2.0 * e[:, 0, :]) / 10.0
    e_acc = (2.0 * e[:, 4, :] - e[:, 3, :] - 2.0 * e[:, 2, :] - e[:, 1, :] + 2.0 * e[:, 0, :]) / 14.0
    return np.stack([e_cur, e_mean, e_vel, e_acc], axis=1)


def fit_apply_block_pca(X_tr: np.ndarray, X_te: np.ndarray, dims: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Train-only per-block SVD PCA projection: X is (N, B, D)."""
    tr_parts, te_parts = [], []
    for bi, k in enumerate(dims):
        A = X_tr[:, bi, :]
        mu = A.mean(axis=0, keepdims=True)
        Ac = A - mu
        _, _, Vt = np.linalg.svd(Ac, full_matrices=False)
        W = Vt[:k].T
        tr_parts.append(Ac @ W)
        te_parts.append((X_te[:, bi, :] - mu) @ W)
    return np.concatenate(tr_parts, axis=1).astype(np.float32), np.concatenate(te_parts, axis=1).astype(np.float32)


def encode_degraded_smolvlm_and_resnet(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Cache (1) real SmolVLM2 embeddings on visually degraded RTX frames,
    (2) real ResNet-18 embeddings on clean & visually degraded frames,
    and (3) real pixel-level visual quality vectors q_v."""
    cache_path = OUT_DIR / "p0_2_vis_degraded_and_resnet_cache.npz"
    if cache_path.exists():
        print("[P0-2] Loaded cached degraded SmolVLM2 + ResNet-18 features.", flush=True)
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_dir = BM_DIR / "frames"
    n = len(rows)

    # Prepare clean & degraded images + observable visual quality vectors q_v
    rng = np.random.default_rng(20261207)
    clean_imgs_all: list[list[np.ndarray]] = []
    deg_imgs_all: list[list[np.ndarray]] = []
    qv_clean = np.zeros((n, 4), dtype=np.float32)
    qv_deg = np.zeros((n, 4), dtype=np.float32)
    for i, r in enumerate(rows):
        c_list, d_list = [], []
        for fn in r["frames"]:
            arr = np.asarray(Image.open(img_dir / fn).convert("RGB"))
            c_list.append(arr)
            d_list.append(degrade_rgb_image(arr, rng, severity=1.0))
        clean_imgs_all.append(c_list)
        deg_imgs_all.append(d_list)
        qv_clean[i] = extract_visual_quality_4d(c_list)
        qv_deg[i] = extract_visual_quality_4d(d_list)

    # 1) Pretrained ResNet-18 pure-vision encoder (from local torch cache!)
    print(f"[P0-2] Extracting pretrained ResNet-18 features (clean & vis-degraded, 2400 frames) on {device}...", flush=True)
    rn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    rn.fc = nn.Identity()
    rn = rn.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def _run_resnet(img_lists: list[list[np.ndarray]]) -> np.ndarray:
        flat = [tf(Image.fromarray(im)) for lst in img_lists for im in lst]
        feats = []
        with torch.inference_mode():
            for i in range(0, len(flat), 64):
                x = torch.stack(flat[i : i + 64]).to(device)
                f = F.normalize(rn(x).float(), p=2, dim=-1).cpu().numpy()
                feats.append(f)
        return np.concatenate(feats, axis=0).reshape(n, 5, 512).astype(np.float32)

    resnet_clean = _run_resnet(clean_imgs_all)
    resnet_deg = _run_resnet(deg_imgs_all)
    del rn
    torch.cuda.empty_cache()

    # 2) Real local SmolVLM2-500M encoding on the 1,200 visually degraded frames
    print(f"[P0-2] Encoding 1,200 visually degraded RTX frames with real local SmolVLM2-500M on {device}...", flush=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(str(MODEL_SNAPSHOT), local_files_only=True)
    proc.image_processor.do_image_splitting = False
    proc.tokenizer.padding_side = "right"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    vlm = AutoModelForImageTextToText.from_pretrained(str(MODEL_SNAPSHOT), local_files_only=True, dtype=dtype).to(device).eval()

    flat_deg_pil = [Image.fromarray(im) for lst in deg_imgs_all for im in lst]
    flat_prompts = []
    for r in rows:
        pr = build_prompt(r["task_target"], r["carrying_confirmed"])
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": pr}]}]
        txt = proc.apply_chat_template(msgs, add_generation_prompt=True)
        flat_prompts.extend([txt] * 5)

    out_embs = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(flat_deg_pil), 10):
            bi = flat_deg_pil[i : i + 10]
            bt = flat_prompts[i : i + 10]
            inputs = proc(text=bt, images=[[im] for im in bi], return_tensors="pt", padding=True).to(device)
            res = vlm(**inputs, output_hidden_states=True, use_cache=False)
            h = res.hidden_states[-1]
            am = inputs["attention_mask"]
            idx = am.sum(dim=1) - 1
            pooled = h[torch.arange(h.size(0), device=device), idx].float()
            pooled = F.normalize(pooled, p=2, dim=-1).cpu().numpy()
            out_embs.append(pooled)
    vlm_deg = np.concatenate(out_embs, axis=0).reshape(n, 4800).astype(np.float32)
    print(f"  [P0-2] Encoded 1,200 degraded frames in {time.perf_counter() - t0:.1f}s!", flush=True)
    del vlm
    torch.cuda.empty_cache()

    res_dict = {
        "vlm_deg": vlm_deg,
        "resnet_clean": resnet_clean,
        "resnet_deg": resnet_deg,
        "qv_clean": qv_clean,
        "qv_deg": qv_deg,
    }
    np.savez_compressed(cache_path, **res_dict)
    return res_dict


# =====================================================================
# Neural Models: Modality Experts, Reliability Gate, GRU, TCN, Cross-Attn
# =====================================================================

class MLPExpert(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 48, n_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReliabilityAdaptiveGate(nn.Module):
    """Learns per-modality reliabilities (r_v, r_k) in (0, 1) from observable quality
    indicators (q_v, q_k) + single-branch predictive entropies (H_v, H_k) + max probs,
    then fuses calibrated probabilities: p = alpha * p_v + (1 - alpha) * p_k.
    Also outputs joint reliability max(r_v, r_k) for dual-degradation abstention!
    """

    def __init__(self, q_dim: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(q_dim),
            nn.Linear(q_dim, 24),
            nn.GELU(),
            nn.Linear(24, 2),
        )

    def forward(self, q_all: torch.Tensor, pv: torch.Tensor, pk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(q_all)
        rel = torch.sigmoid(raw)  # (B, 2) -> (r_v, r_k) in (0, 1)
        rv = rel[:, 0:1]
        rk = rel[:, 1:2]
        alpha = rv / (rv + rk + 1e-6)
        p_fuse = alpha * pv + (1.0 - alpha) * pk
        return p_fuse, alpha.squeeze(-1), rel


class GRUMultimodal(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 48, n_classes: int = 4) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.gru = nn.GRU(in_dim, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.ln(x_seq))
        return self.head(h[:, -1, :])


class TCNMultimodal(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 48, n_classes: int = 4) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.c1 = nn.Conv1d(in_dim, hidden, kernel_size=2, dilation=1)
        self.c2 = nn.Conv1d(hidden, hidden, kernel_size=2, dilation=2)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # Causal left padding
        x = self.ln(x_seq).transpose(1, 2)  # (B, D, T=5)
        x = F.gelu(self.c1(F.pad(x, (1, 0))))
        x = F.gelu(self.c2(F.pad(x, (2, 0))))
        return self.head(x[:, :, -1])


class CrossAttentionFusion(nn.Module):
    def __init__(self, v_dim: int, k_dim: int, d_model: int = 32, n_classes: int = 4) -> None:
        super().__init__()
        self.v_proj = nn.Linear(v_dim, d_model)
        self.k_proj = nn.Linear(k_dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True, dropout=0.1)
        self.ln = nn.LayerNorm(d_model * 2)
        self.head = nn.Linear(d_model * 2, n_classes)

    def forward(self, v_seq: torch.Tensor, k_vec: torch.Tensor) -> torch.Tensor:
        vt = self.v_proj(v_seq)                # (B, 5, d)
        kq = self.k_proj(k_vec).unsqueeze(1)   # (B, 1, d)
        out, _ = self.attn(kq, vt, vt)
        z = self.ln(torch.cat([kq.squeeze(1), out.squeeze(1)], dim=-1))
        return self.head(z)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.2, max_iter=40)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lt / torch.exp(log_t).clamp(0.2, 5.0), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.2, 5.0).item())


def train_torch_cls(model: nn.Module, x_inputs: tuple[np.ndarray, ...], y: np.ndarray, epochs: int = 90, lr: float = 3e-3, wd: float = 1e-2, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ts = [torch.tensor(a, dtype=torch.float32) for a in x_inputs]
    yt = torch.tensor(y, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(*ts)
        loss = F.cross_entropy(logits, yt)
        loss.backward()
        opt.step()
    model.eval()
    return model


def entropy_norm_np(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-8, 1.0)
    return (-np.sum(pc * np.log(pc), axis=-1) / math.log(4.0)).astype(np.float32)


def cluster_paired_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: list[str], n_perm: int = 4000) -> dict[str, Any]:
    """Group-clustered paired permutation test over the 48 independent scenario groups!"""
    uniq_g = sorted(set(groups))
    g_arr = np.array(groups)
    acc_a, acc_b = [], []
    for g in uniq_g:
        m = (g_arr == g)
        acc_a.append(float(np.mean(pred_a[m] == y_true[m])))
        acc_b.append(float(np.mean(pred_b[m] == y_true[m])))
    diff = np.array(acc_a) - np.array(acc_b)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(diff), size=(n_perm, len(diff)))
    bmeans = diff[idx].mean(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    pmeans = (signs * diff[None, :]).mean(axis=1)
    p = float((np.sum(np.abs(pmeans) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    return {
        "n_groups": len(uniq_g),
        "mean_group_acc_diff": round(obs * 100.0, 2),
        "ci95_pp": [round(float(np.percentile(bmeans, 2.5)) * 100.0, 2), round(float(np.percentile(bmeans, 97.5)) * 100.0, 2)],
        "cluster_p": round(p, 5),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (BM_DIR / "dataset_240.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    n = len(rows)
    y = np.array([LABEL_TO_IDX[r["label"]] for r in rows], dtype=int)
    groups = [r["source_group"] for r in rows]
    vis_busy_mask = np.array([bool(r["human_visually_busy"]) for r in rows], dtype=bool)
    folds = make_group_folds(groups, n_folds=5, seed=42)

    z_clean = np.load(BM_DIR / "smolvlm2_240_features.npz")
    vlm_clean_5 = z_clean["full"].astype(np.float32)  # (240, 4800)
    deg_cache = encode_degraded_smolvlm_and_resnet(rows)
    vlm_deg_5 = deg_cache["vlm_deg"].astype(np.float32)
    resnet_clean_5 = deg_cache["resnet_clean"].astype(np.float32)
    resnet_deg_5 = deg_cache["resnet_deg"].astype(np.float32)
    qv_clean = deg_cache["qv_clean"].astype(np.float32)
    qv_deg = deg_cache["qv_deg"].astype(np.float32)

    # Build clean & kin-degraded (4cm + 25% drop) 18-D states + observable kinematic quality q_k
    rng_k = np.random.default_rng(12345)
    s18_clean = np.zeros((n, 18), dtype=np.float32)
    qk_clean = np.zeros((n, 4), dtype=np.float32)
    s18_kdeg = np.zeros((n, 18), dtype=np.float32)
    qk_kdeg = np.zeros((n, 4), dtype=np.float32)
    for i, r in enumerate(rows):
        rc, qc = degrade_kinematics_row(r, rng_k, noise_std=0.0, drop_prob=0.0)
        s18_clean[i] = extract_causal_state_18d(rc)
        qk_clean[i] = qc
        rk, qk = degrade_kinematics_row(r, rng_k, noise_std=0.04, drop_prob=0.25)
        s18_kdeg[i] = extract_causal_state_18d(rk)
        qk_kdeg[i] = qk

    # True all-5-frame orthogonal visual features: (N, 4, 960)
    v_all5_clean = extract_all5_orthogonal_visual(vlm_clean_5)
    v_all5_deg = extract_all5_orthogonal_visual(vlm_deg_5)

    # Also build 5-step ResNet orthogonal features: (N, 4, 512)
    def _rn_orth(rn5: np.ndarray) -> np.ndarray:
        e_cur = rn5[:, 4, :]
        e_mean = rn5.mean(axis=1)
        e_vel = (2.0 * rn5[:, 4, :] + rn5[:, 3, :] - rn5[:, 1, :] - 2.0 * rn5[:, 0, :]) / 10.0
        e_acc = (2.0 * rn5[:, 4, :] - rn5[:, 3, :] - 2.0 * rn5[:, 2, :] - rn5[:, 1, :] + 2.0 * rn5[:, 0, :]) / 14.0
        return np.stack([e_cur, e_mean, e_vel, e_acc], axis=1)

    rn_orth_clean = _rn_orth(resnet_clean_5)
    rn_orth_deg = _rn_orth(resnet_deg_5)

    # Four test regimes evaluated strictly out-of-fold (48 independent groups!)
    regimes = ("clean", "kin_degraded_4cm_25drop", "vis_degraded_blur_occl", "dual_degraded")
    model_names = (
        "ResNet18_PureVision",
        "State_Only_18D",
        "VLM_All5_PureVision",
        "FixedConcat_All5",
        "GRU_Multimodal",
        "TCN_Multimodal",
        "CrossAttention_Fusion",
        "Ours_ReliabilityAdaptive",
    )
    oof_probs: dict[str, dict[str, np.ndarray]] = {
        m: {rg: np.zeros((n, 4), dtype=np.float32) for rg in regimes} for m in model_names
    }
    oof_alpha: dict[str, np.ndarray] = {rg: np.zeros(n, dtype=np.float32) for rg in regimes}
    oof_rel: dict[str, np.ndarray] = {rg: np.zeros((n, 2), dtype=np.float32) for rg in regimes}

    print("[P0-2/4] Running 5-fold group-isolated CV across 8 models x 4 degradation regimes...", flush=True)
    for fi, (tr_idx, te_idx) in enumerate(folds):
        y_tr = y[tr_idx]
        # Standardize 18-D state strictly on training fold
        s_mu = s18_clean[tr_idx].mean(axis=0, keepdims=True)
        s_sd = s18_clean[tr_idx].std(axis=0, keepdims=True) + 1e-6
        S_tr_c = (s18_clean[tr_idx] - s_mu) / s_sd
        S_te_c = (s18_clean[te_idx] - s_mu) / s_sd
        S_te_k = (s18_kdeg[te_idx] - s_mu) / s_sd

        # Train-only all-5-frame orthogonal PCA (6+4+6+4 = 20 dims; uses ALL 5 frames!)
        V_tr_c, V_te_c = fit_apply_block_pca(v_all5_clean[tr_idx], v_all5_clean[te_idx], (6, 4, 6, 4))
        _, V_te_d = fit_apply_block_pca(v_all5_clean[tr_idx], v_all5_deg[te_idx], (6, 4, 6, 4))
        _, V_tr_d = fit_apply_block_pca(v_all5_clean[tr_idx], v_all5_deg[tr_idx], (6, 4, 6, 4))
        v_mu, v_sd = V_tr_c.mean(0, keepdims=True), V_tr_c.std(0, keepdims=True) + 1e-6
        V_tr_c, V_te_c, V_te_d, V_tr_d = (V_tr_c - v_mu) / v_sd, (V_te_c - v_mu) / v_sd, (V_te_d - v_mu) / v_sd, (V_tr_d - v_mu) / v_sd

        # ResNet-18 PCA (6+4+6+4 = 20 dims)
        RN_tr_c, RN_te_c = fit_apply_block_pca(rn_orth_clean[tr_idx], rn_orth_clean[te_idx], (6, 4, 6, 4))
        _, RN_te_d = fit_apply_block_pca(rn_orth_clean[tr_idx], rn_orth_deg[te_idx], (6, 4, 6, 4))
        rn_mu, rn_sd = RN_tr_c.mean(0, keepdims=True), RN_tr_c.std(0, keepdims=True) + 1e-6
        RN_tr_c, RN_te_c, RN_te_d = (RN_tr_c - rn_mu) / rn_sd, (RN_te_c - rn_mu) / rn_sd, (RN_te_d - rn_mu) / rn_sd

        # Per-frame 5-step sequence PCA (12 dims/frame) for GRU, TCN, Cross-Attention
        Vseq_tr_raw = vlm_clean_5[tr_idx].reshape(-1, 5, 960)
        Vseq_te_c_raw = vlm_clean_5[te_idx].reshape(-1, 5, 960)
        Vseq_te_d_raw = vlm_deg_5[te_idx].reshape(-1, 5, 960)
        flat_mu = Vseq_tr_raw.reshape(-1, 960).mean(0, keepdims=True)
        _, _, Vt_seq = np.linalg.svd(Vseq_tr_raw.reshape(-1, 960) - flat_mu, full_matrices=False)
        W_seq = Vt_seq[:12].T
        Vseq_tr = ((Vseq_tr_raw - flat_mu) @ W_seq).astype(np.float32)
        Vseq_te_c = ((Vseq_te_c_raw - flat_mu) @ W_seq).astype(np.float32)
        Vseq_te_d = ((Vseq_te_d_raw - flat_mu) @ W_seq).astype(np.float32)

        def _make_seq_in(vseq: np.ndarray, s_vec: np.ndarray) -> np.ndarray:
            s_rep = np.repeat(s_vec[:, None, :], 5, axis=1)
            return np.concatenate([vseq, s_rep], axis=-1).astype(np.float32)

        # ---- Train base experts (3-seed ensembles for stability) ----
        def _fit_ens(in_dim: int, X_tr: np.ndarray, X_evals: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
            tr_l = np.zeros((len(X_tr), 4), dtype=np.float32)
            ev_ls = [np.zeros((len(Xe), 4), dtype=np.float32) for Xe in X_evals]
            for sd in range(3):
                m = train_torch_cls(MLPExpert(in_dim, 48), (X_tr,), y_tr, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
                with torch.no_grad():
                    tr_l += m(torch.tensor(X_tr)).numpy() / 3.0
                    for j, Xe in enumerate(X_evals):
                        ev_ls[j] += m(torch.tensor(Xe)).numpy() / 3.0
            T = fit_temperature(tr_l, y_tr)
            p_tr = torch.softmax(torch.tensor(tr_l / T), dim=-1).numpy()
            p_evs = [torch.softmax(torch.tensor(el / T), dim=-1).numpy() for el in ev_ls]
            return p_tr, p_evs

        # 1) ResNet-18 Pure Vision
        _, (p_rn_c, p_rn_d) = _fit_ens(20, RN_tr_c, [RN_te_c, RN_te_d])
        oof_probs["ResNet18_PureVision"]["clean"][te_idx] = p_rn_c
        oof_probs["ResNet18_PureVision"]["kin_degraded_4cm_25drop"][te_idx] = p_rn_c
        oof_probs["ResNet18_PureVision"]["vis_degraded_blur_occl"][te_idx] = p_rn_d
        oof_probs["ResNet18_PureVision"]["dual_degraded"][te_idx] = p_rn_d

        # 2) State-Only 18D
        p_k_tr_c, (p_k_te_c, p_k_te_k) = _fit_ens(18, S_tr_c, [S_te_c, S_te_k])
        oof_probs["State_Only_18D"]["clean"][te_idx] = p_k_te_c
        oof_probs["State_Only_18D"]["kin_degraded_4cm_25drop"][te_idx] = p_k_te_k
        oof_probs["State_Only_18D"]["vis_degraded_blur_occl"][te_idx] = p_k_te_c
        oof_probs["State_Only_18D"]["dual_degraded"][te_idx] = p_k_te_k

        # 3) VLM All-5 Pure Vision
        p_v_tr_c, (p_v_te_c, p_v_te_d, p_v_tr_d) = _fit_ens(20, V_tr_c, [V_te_c, V_te_d, V_tr_d])
        oof_probs["VLM_All5_PureVision"]["clean"][te_idx] = p_v_te_c
        oof_probs["VLM_All5_PureVision"]["kin_degraded_4cm_25drop"][te_idx] = p_v_te_c
        oof_probs["VLM_All5_PureVision"]["vis_degraded_blur_occl"][te_idx] = p_v_te_d
        oof_probs["VLM_All5_PureVision"]["dual_degraded"][te_idx] = p_v_te_d

        # 4) Fixed Concatenation All-5
        X_fc_tr = np.concatenate([V_tr_c, S_tr_c], axis=1)
        _, (p_fc_cc, p_fc_ck, p_fc_dc, p_fc_dk) = _fit_ens(38, X_fc_tr, [
            np.concatenate([V_te_c, S_te_c], axis=1),
            np.concatenate([V_te_c, S_te_k], axis=1),
            np.concatenate([V_te_d, S_te_c], axis=1),
            np.concatenate([V_te_d, S_te_k], axis=1),
        ])
        oof_probs["FixedConcat_All5"]["clean"][te_idx] = p_fc_cc
        oof_probs["FixedConcat_All5"]["kin_degraded_4cm_25drop"][te_idx] = p_fc_ck
        oof_probs["FixedConcat_All5"]["vis_degraded_blur_occl"][te_idx] = p_fc_dc
        oof_probs["FixedConcat_All5"]["dual_degraded"][te_idx] = p_fc_dk

        # 5) GRU Multimodal & 6) TCN Multimodal & 7) Cross-Attention
        seq_tr = _make_seq_in(Vseq_tr, S_tr_c)
        seq_evals = [
            _make_seq_in(Vseq_te_c, S_te_c),
            _make_seq_in(Vseq_te_c, S_te_k),
            _make_seq_in(Vseq_te_d, S_te_c),
            _make_seq_in(Vseq_te_d, S_te_k),
        ]
        for mname, cls in (("GRU_Multimodal", GRUMultimodal), ("TCN_Multimodal", TCNMultimodal)):
            ev_ls = [np.zeros((len(te_idx), 4), dtype=np.float32) for _ in range(4)]
            for sd in range(3):
                mod = train_torch_cls(cls(30, 48), (seq_tr,), y_tr, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
                with torch.no_grad():
                    for j, xe in enumerate(seq_evals):
                        ev_ls[j] += torch.softmax(mod(torch.tensor(xe)), dim=-1).numpy() / 3.0
            for rg, pr in zip(regimes, ev_ls):
                oof_probs[mname][rg][te_idx] = pr

        ca_ev = [np.zeros((len(te_idx), 4), dtype=np.float32) for _ in range(4)]
        ca_inputs = [(Vseq_te_c, S_te_c), (Vseq_te_c, S_te_k), (Vseq_te_d, S_te_c), (Vseq_te_d, S_te_k)]
        for sd in range(3):
            mod = train_torch_cls(CrossAttentionFusion(12, 18, 32), (Vseq_tr, S_tr_c), y_tr, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
            with torch.no_grad():
                for j, (vs, ks) in enumerate(ca_inputs):
                    ca_ev[j] += torch.softmax(mod(torch.tensor(vs), torch.tensor(ks)), dim=-1).numpy() / 3.0
        for rg, pr in zip(regimes, ca_ev):
            oof_probs["CrossAttention_Fusion"][rg][te_idx] = pr

        # 8) OURS: Reliability-Aware Adaptive Multimodal Fusion (Modality-Dropout Cross-Degradation Training!)
        # Build synthetic degraded training samples STRICTLY inside tr_idx (zero leakage!)
        rng_tr = np.random.default_rng(700 + fi)
        # Train kinematic expert probabilities on degraded tr_idx kinematics
        S_tr_k_list, qk_tr_k_list = [], []
        for idx_i in tr_idx:
            rk, qk = degrade_kinematics_row(rows[idx_i], rng_tr, noise_std=float(rng_tr.uniform(0.025, 0.06)), drop_prob=float(rng_tr.uniform(0.15, 0.40)))
            S_tr_k_list.append((extract_causal_state_18d(rk) - s_mu[0]) / s_sd[0])
            qk_tr_k_list.append(qk)
        S_tr_k = np.asarray(S_tr_k_list, dtype=np.float32)
        qk_tr_k = np.asarray(qk_tr_k_list, dtype=np.float32)
        _, (p_k_tr_k,) = _fit_ens(18, S_tr_c, [S_tr_k])

        def _build_gate_feat(qv: np.ndarray, qk: np.ndarray, pv: np.ndarray, pk: np.ndarray) -> np.ndarray:
            hv = entropy_norm_np(pv)[:, None]
            hk = entropy_norm_np(pk)[:, None]
            mv = np.max(pv, axis=-1, keepdims=True)
            mk = np.max(pk, axis=-1, keepdims=True)
            return np.concatenate([qv, qk, hv, hk, mv, mk], axis=1).astype(np.float32)

        # 4 training regimes for the reliability gate: (clean, kin-deg, vis-deg, dual-deg)
        # Explicit supervision targets for (r_v, r_k) health + NLL classification loss on fused p!
        G_tr_list, PV_tr_list, PK_tr_list, Y_tr_list, R_tgt_list = [], [], [], [], []
        for (qv_a, qk_a, pv_a, pk_a, r_tgt) in [
            (qv_clean[tr_idx], qk_clean[tr_idx], p_v_tr_c, p_k_tr_c, [0.95, 0.90]),
            (qv_clean[tr_idx], qk_tr_k, p_v_tr_c, p_k_tr_k, [0.95, 0.08]),
            (qv_deg[tr_idx], qk_clean[tr_idx], p_v_tr_d, p_k_tr_c, [0.08, 0.95]),
            (qv_deg[tr_idx], qk_tr_k, p_v_tr_d, p_k_tr_k, [0.10, 0.10]),
        ]:
            G_tr_list.append(_build_gate_feat(qv_a, qk_a, pv_a, pk_a))
            PV_tr_list.append(pv_a)
            PK_tr_list.append(pk_a)
            Y_tr_list.append(y_tr)
            R_tgt_list.append(np.tile(np.array(r_tgt, dtype=np.float32), (len(tr_idx), 1)))

        G_tr_all = np.concatenate(G_tr_list, axis=0)
        PV_tr_all = np.concatenate(PV_tr_list, axis=0)
        PK_tr_all = np.concatenate(PK_tr_list, axis=0)
        Y_tr_all = np.concatenate(Y_tr_list, axis=0)
        R_tgt_all = np.concatenate(R_tgt_list, axis=0)

        g_mu, g_sd = G_tr_all.mean(0, keepdims=True), G_tr_all.std(0, keepdims=True) + 1e-6
        G_tr_n = (G_tr_all - g_mu) / g_sd

        torch.manual_seed(900 + fi)
        gate_net = ReliabilityAdaptiveGate(q_dim=12)
        opt_g = torch.optim.AdamW(gate_net.parameters(), lr=5e-3, weight_decay=1e-2)
        tg = torch.tensor(G_tr_n, dtype=torch.float32)
        tpv = torch.tensor(PV_tr_all, dtype=torch.float32)
        tpk = torch.tensor(PK_tr_all, dtype=torch.float32)
        ty = torch.tensor(Y_tr_all, dtype=torch.long)
        tr_tgt = torch.tensor(R_tgt_all, dtype=torch.float32)

        gate_net.train()
        for _ in range(160):
            opt_g.zero_grad()
            pf, _, rel = gate_net(tg, tpv, tpk)
            loss_cls = F.nll_loss(torch.log(pf.clamp(1e-7, 1.0)), ty)
            loss_rel = F.binary_cross_entropy(rel.clamp(1e-5, 1.0 - 1e-5), tr_tgt)
            loss = loss_cls + 0.6 * loss_rel
            loss.backward()
            opt_g.step()
        gate_net.eval()

        eval_cfgs = [
            ("clean", qv_clean[te_idx], qk_clean[te_idx], p_v_te_c, p_k_te_c),
            ("kin_degraded_4cm_25drop", qv_clean[te_idx], qk_kdeg[te_idx], p_v_te_c, p_k_te_k),
            ("vis_degraded_blur_occl", qv_deg[te_idx], qk_clean[te_idx], p_v_te_d, p_k_te_c),
            ("dual_degraded", qv_deg[te_idx], qk_kdeg[te_idx], p_v_te_d, p_k_te_k),
        ]
        with torch.no_grad():
            for rg, qv_e, qk_e, pv_e, pk_e in eval_cfgs:
                ge = (_build_gate_feat(qv_e, qk_e, pv_e, pk_e) - g_mu) / g_sd
                pf, al, rl = gate_net(
                    torch.tensor(ge, dtype=torch.float32),
                    torch.tensor(pv_e, dtype=torch.float32),
                    torch.tensor(pk_e, dtype=torch.float32),
                )
                oof_probs["Ours_ReliabilityAdaptive"][rg][te_idx] = pf.numpy()
                oof_alpha[rg][te_idx] = al.numpy()
                oof_rel[rg][te_idx] = rl.numpy()

    # Summarize all 8 models across all 4 regimes!
    summary: dict[str, dict[str, Any]] = {}
    for m in model_names:
        summary[m] = {}
        for rg in regimes:
            pr = oof_probs[m][rg]
            yp = np.argmax(pr, axis=1)
            acc = float(np.mean(yp == y))
            mf1 = float(macro_f1_score(y, yp, n_classes=4))
            vis_busy_fd = int(np.sum((yp == 3) & vis_busy_mask))
            all_fd = int(np.sum((yp == 3) & (y != 3)))
            entry: dict[str, Any] = {
                "acc_pct": round(acc * 100.0, 2),
                "macro_f1_pct": round(mf1 * 100.0, 2),
                "vis_busy_false_del_of_20": vis_busy_fd,
                "total_false_del": all_fd,
            }
            if m == "Ours_ReliabilityAdaptive":
                rel_max = np.max(oof_rel[rg], axis=1)
                abstain = rel_max < 0.30
                yp_ab = yp.copy()
                yp_ab[abstain] = LABEL_TO_IDX["wait_for_target"]
                entry["mean_alpha_vision"] = round(float(np.mean(oof_alpha[rg])), 4)
                entry["mean_rel_vis"] = round(float(np.mean(oof_rel[rg][:, 0])), 4)
                entry["mean_rel_kin"] = round(float(np.mean(oof_rel[rg][:, 1])), 4)
                entry["abstention_rate_pct"] = round(100.0 * float(np.mean(abstain)), 2)
                entry["false_del_after_abstention"] = int(np.sum((yp_ab == 3) & (y != 3)))
            summary[m][rg] = entry

    print("\n=== P0-2 & P0-4 SLOW-SYSTEM CROSS-DEGRADATION MATRIX (48 Groups, 5-Fold CV, NO Oracle Busy) ===", flush=True)
    print(f"{'Model':26s} | {'Clean F1':>8s} | {'KinDeg F1':>9s} | {'VisDeg F1':>9s} | {'DualDeg F1':>10s} | {'VisBusy FD':>10s}", flush=True)
    for m in model_names:
        s = summary[m]
        print(f"{m:26s} | {s['clean']['macro_f1_pct']:7.2f}% | {s['kin_degraded_4cm_25drop']['macro_f1_pct']:8.2f}% | "
              f"{s['vis_degraded_blur_occl']['macro_f1_pct']:8.2f}% | {s['dual_degraded']['macro_f1_pct']:9.2f}% | "
              f"{s['clean']['vis_busy_false_del_of_20']:>7d}/20", flush=True)

    print("\n=== Reliability Gate Diagnostics (Ours_ReliabilityAdaptive) ===", flush=True)
    for rg in regimes:
        s = summary["Ours_ReliabilityAdaptive"][rg]
        print(f"  {rg:26s} | alpha_vis={s['mean_alpha_vision']:.3f} | rel=(v:{s['mean_rel_vis']:.3f}, k:{s['mean_rel_kin']:.3f}) "
              f"| abstain={s['abstention_rate_pct']:5.1f}% | FD(raw->abstain)={s['total_false_del']}->{s['false_del_after_abstention']}", flush=True)

    # Group-clustered statistical tests (Ours vs FixedConcat, GRU, TCN, CrossAttn, ResNet18)
    cluster_tests = {}
    for rg in ("clean", "kin_degraded_4cm_25drop", "vis_degraded_blur_occl"):
        yp_ours = np.argmax(oof_probs["Ours_ReliabilityAdaptive"][rg], axis=1)
        for base in ("FixedConcat_All5", "GRU_Multimodal", "TCN_Multimodal", "CrossAttention_Fusion", "ResNet18_PureVision", "State_Only_18D"):
            yp_b = np.argmax(oof_probs[base][rg], axis=1)
            cluster_tests[f"{rg}__Ours_vs_{base}"] = cluster_paired_test(y, yp_ours, yp_b, groups)

    # Save 2D PCA projection of SmolVLM2 all-5 visual features for visualization figure!
    v_flat = v_all5_clean.reshape(n, -1)
    vc = v_flat - v_flat.mean(0, keepdims=True)
    _, _, Vt2 = np.linalg.svd(vc, full_matrices=False)
    coords_2d = (vc @ Vt2[:2].T).astype(np.float32)

    report = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "n_clips": n,
        "n_groups": len(set(groups)),
        "models_4regime_summary": summary,
        "cluster_paired_tests_48groups": cluster_tests,
        "pca_2d_coords": coords_2d.round(4).tolist(),
        "labels": [CANONICAL_LABELS[i] for i in y],
        "vis_busy_mask": vis_busy_mask.tolist(),
    }
    out_path = OUT_DIR / "p0_2_adaptive_fusion_and_slow_baselines.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[P0-2/4] Saved complete report -> {out_path} ({report['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()
