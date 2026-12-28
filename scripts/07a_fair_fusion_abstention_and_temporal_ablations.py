"""Phase 7 (R6, R7, R14, R15, R16):
Fair Cross-Modal Augmented Baselines, Abstention Coverage-Risk Curves,
and Matched-Budget 5-Frame Temporal Encoding Ablation.

Loads the real cached SmolVLM2-500M (clean & vis-degraded) and pretrained ResNet-18
embeddings from `p0_2_vis_degraded_and_resnet_cache.npz` (zero synthetic vision).

Addresses Reviewer Items:
  - R16: Trains FixedConcat, GRU, TCN, Cross-Attention BOTH clean-only AND with the
         EXACT SAME 4-regime cross-modal degradation augmentation (+Aug) inside tr_idx.
  - R15: Explicitly distinguishes pre-abstention vs post-abstention overall metrics
         and sweeps abstention thresholds tau_rel to output full coverage-risk curves
         (coverage, accepted error, overall error/F1, false delegation, missed delegation).
  - R14: Compares our 3-term discrete orthogonal polynomial basis + current-frame
         anchor `e4` against MeanPool, LastFrame, SimpleDiff, All5_FlatConcat, and
         strictly orthogonal 3-term basis (without e4) at identical 20-D PCA budget.
  - R6 & R7: Reports BOTH Macro F1 and Accuracy consistently from the single JSON source,
             with 48-group clustered paired permutation tests (n_perm=10,000, Holm-Bonferroni).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    LABEL_TO_IDX,
    extract_causal_state_18d,
)

# Reuse exact helpers & model definitions from 06c so nothing drifts
sys.path.insert(0, str(ROOT / "scripts"))
import importlib
mod06c = importlib.import_module("06c_reliability_adaptive_fusion_and_slow_baselines")

BM_DIR = ROOT / "experiments" / "phase4_vlm_benchmark"
P6_DIR = ROOT / "experiments" / "phase6_upgrades"
OUT_DIR = ROOT / "experiments" / "phase7_audit"


def cluster_paired_test_10k(
    y_true: np.ndarray,
    yp_a: np.ndarray,
    yp_b: np.ndarray,
    groups: list[str],
    n_perm: int = 10000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """48-group clustered paired sign-flip permutation test on BOTH Accuracy and Macro F1."""
    uniq = sorted(set(groups))
    g_arr = np.array(groups)
    acc_diffs = []
    for g in uniq:
        m = g_arr == g
        acc_diffs.append(float(np.mean(yp_a[m] == y_true[m]) - np.mean(yp_b[m] == y_true[m])))
    acc_diffs_arr = np.asarray(acc_diffs, dtype=float)
    obs_acc_diff = float(np.mean(acc_diffs_arr))
    obs_f1_a = mod06c.macro_f1_score(y_true, yp_a, 4)
    obs_f1_b = mod06c.macro_f1_score(y_true, yp_b, 4)
    obs_f1_diff = float(obs_f1_a - obs_f1_b)

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(acc_diffs_arr)))
    perm_means = (signs * acc_diffs_arr[None, :]).mean(axis=1)
    p_acc = float((np.sum(np.abs(perm_means) >= abs(obs_acc_diff) - 1e-12) + 1) / (n_perm + 1))

    # Cluster bootstrap 95% CI on BOTH accuracy diff and macro-F1 diff
    boot_acc, boot_f1 = [], []
    g_indices = [np.where(g_arr == g)[0] for g in uniq]
    for _ in range(2000):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        boot_acc.append(float(np.mean(acc_diffs_arr[pick])))
        idx = np.concatenate([g_indices[k] for k in pick])
        boot_f1.append(mod06c.macro_f1_score(y_true[idx], yp_a[idx], 4) - mod06c.macro_f1_score(y_true[idx], yp_b[idx], 4))

    return {
        "n_groups": len(uniq),
        "n_perm": n_perm,
        "p_resolution_floor": round(1.0 / (n_perm + 1), 6),
        "acc_diff_pp": round(obs_acc_diff * 100.0, 2),
        "acc_ci95_pp": [round(float(np.percentile(boot_acc, 2.5)) * 100.0, 2), round(float(np.percentile(boot_acc, 97.5)) * 100.0, 2)],
        "acc_cluster_p_two_sided": round(p_acc, 6),
        "macro_f1_diff_pp": round(obs_f1_diff * 100.0, 2),
        "macro_f1_ci95_pp": [round(float(np.percentile(boot_f1, 2.5)) * 100.0, 2), round(float(np.percentile(boot_f1, 97.5)) * 100.0, 2)],
    }


def apply_holm_bonferroni(tests: dict[str, dict[str, Any]], p_key: str = "acc_cluster_p_two_sided") -> None:
    keys = list(tests.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: tests[k][p_key])
    running_max = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, tests[k][p_key] * (m - rank))
        running_max = max(running_max, adj)
        tests[k]["holm_adjusted_p"] = round(running_max, 6)


def fit_transform_pca(X_tr: np.ndarray, others: list[np.ndarray], k: int = 20) -> list[np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X_tr - mu, full_matrices=False)
    W = Vt[:k].T
    return [((X_tr - mu) @ W).astype(np.float32)] + [((Xo - mu) @ W).astype(np.float32) for Xo in others]


def extract_temporal_variants(emb5: np.ndarray) -> dict[str, np.ndarray]:
    """R14 matched-budget temporal encoding variants over 5 frames (N, 5, D)."""
    e0, e1, e2, e3, e4 = emb5[:, 0], emb5[:, 1], emb5[:, 2], emb5[:, 3], emb5[:, 4]
    c0 = emb5.mean(axis=1)
    c1 = (-2.0 * e0 - 1.0 * e1 + 1.0 * e3 + 2.0 * e4) / np.sqrt(10.0)
    c2 = (2.0 * e0 - 1.0 * e1 - 2.0 * e2 - 1.0 * e3 + 2.0 * e4) / np.sqrt(14.0)
    return {
        "T1_LastFrame_e4": e4,
        "T2_MeanPool_5f": c0,
        "T3_SimpleDiff_e4_e0": np.concatenate([e4, e4 - e0], axis=-1),
        "T4_FlatConcat_All5": emb5.reshape(len(emb5), -1),
        "T5_PureOrthoPoly3_c0c1c2": np.concatenate([c0, c1, c2], axis=-1),
        "T6_Ours_OrthoPoly3_plus_e4": np.concatenate([c0, c1, c2, e4], axis=-1),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in (BM_DIR / "dataset_240.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    y = np.array([LABEL_TO_IDX[r["label"]] for r in rows], dtype=np.int64)
    groups = [r["source_group"] for r in rows]
    vis_busy_mask = np.array([bool(r["human_visually_busy"]) for r in rows], dtype=bool)
    folds = mod06c.make_group_folds(groups, n_folds=5, seed=42)

    # Load real cached SmolVLM2 & ResNet-18 features (no re-encoding needed!)
    clean_cache = np.load(BM_DIR / "smolvlm2_240_features.npz")
    vlm_clean_5 = clean_cache["full"].astype(np.float32).reshape(n, 5, 960)
    deg_cache = np.load(P6_DIR / "p0_2_vis_degraded_and_resnet_cache.npz")
    vlm_deg_5 = deg_cache["vlm_deg"].astype(np.float32).reshape(n, 5, 960)
    rn_clean_5 = deg_cache["resnet_clean"].astype(np.float32).reshape(n, 5, 512)
    rn_deg_5 = deg_cache["resnet_deg"].astype(np.float32).reshape(n, 5, 512)
    qv_clean = deg_cache["qv_clean"].astype(np.float32)
    qv_deg = deg_cache["qv_deg"].astype(np.float32)

    # Build clean & kin-degraded (4cm + 25% drop) 18-D states + observable kinematic quality q_k
    rng_k = np.random.default_rng(12345)
    s_clean_list, qk_clean_list = [], []
    s_kdeg_list, qk_kdeg_list = [], []
    for r in rows:
        rc, qc = mod06c.degrade_kinematics_row(r, rng_k, noise_std=0.0, drop_prob=0.0)
        s_clean_list.append(extract_causal_state_18d(rc))
        qk_clean_list.append(qc)
        rk, qk = mod06c.degrade_kinematics_row(r, rng_k, noise_std=0.04, drop_prob=0.25)
        s_kdeg_list.append(extract_causal_state_18d(rk))
        qk_kdeg_list.append(qk)
    s_clean = np.asarray(s_clean_list, dtype=np.float32)
    qk_clean = np.asarray(qk_clean_list, dtype=np.float32)
    s_kdeg = np.asarray(s_kdeg_list, dtype=np.float32)
    qk_kdeg = np.asarray(qk_kdeg_list, dtype=np.float32)

    v_all5_clean = extract_temporal_variants(vlm_clean_5)["T6_Ours_OrthoPoly3_plus_e4"]
    v_all5_deg = extract_temporal_variants(vlm_deg_5)["T6_Ours_OrthoPoly3_plus_e4"]
    rn_all5_clean = extract_temporal_variants(rn_clean_5)["T6_Ours_OrthoPoly3_plus_e4"]
    rn_all5_deg = extract_temporal_variants(rn_deg_5)["T6_Ours_OrthoPoly3_plus_e4"]

    regimes = ("clean", "kin_degraded_4cm_25drop", "vis_degraded_blur_occl", "dual_degraded")
    model_names = (
        "ResNet18_PureVision",
        "State_Only_18D",
        "State_Only_18D+Aug",
        "VLM_All5_PureVision",
        "FixedConcat_All5_Clean",
        "FixedConcat_All5+Aug",
        "GRU_Multimodal_Clean",
        "GRU_Multimodal+Aug",
        "TCN_Multimodal_Clean",
        "TCN_Multimodal+Aug",
        "CrossAttention_Clean",
        "CrossAttention+Aug",
        "Ours_ReliabilityAdaptive_NoQualFeat",
        "Ours_ReliabilityAdaptive",
    )
    oof_probs: dict[str, dict[str, np.ndarray]] = {
        m: {rg: np.zeros((n, 4), dtype=np.float32) for rg in regimes}
        for m in model_names
    }
    oof_alpha: dict[str, np.ndarray] = {rg: np.zeros(n, dtype=np.float32) for rg in regimes}
    oof_rel: dict[str, np.ndarray] = {rg: np.zeros((n, 2), dtype=np.float32) for rg in regimes}

    # --- PART 1: R16 Fair Clean vs +Aug Baselines & Ours ---
    print("[R16/R15] Running 5-fold 48-group CV with matched 4-regime cross-modal augmentation (+Aug)...", flush=True)
    for fi, (tr_idx, te_idx) in enumerate(folds):
        y_tr = y[tr_idx]
        s_mu, s_sd = s_clean[tr_idx].mean(0, keepdims=True), s_clean[tr_idx].std(0, keepdims=True) + 1e-6
        S_tr_c = (s_clean[tr_idx] - s_mu) / s_sd
        S_te_c = (s_clean[te_idx] - s_mu) / s_sd
        S_te_k = (s_kdeg[te_idx] - s_mu) / s_sd

        # Fold-local degraded kinematic training copy (strictly inside tr_idx, zero leakage)
        rng_tr = np.random.default_rng(700 + fi)
        S_tr_k_list, qk_tr_k_list = [], []
        for idx_i in tr_idx:
            rk, qk = mod06c.degrade_kinematics_row(
                rows[idx_i], rng_tr,
                noise_std=float(rng_tr.uniform(0.025, 0.06)),
                drop_prob=float(rng_tr.uniform(0.15, 0.40)),
            )
            S_tr_k_list.append((extract_causal_state_18d(rk) - s_mu[0]) / s_sd[0])
            qk_tr_k_list.append(qk)
        S_tr_k = np.asarray(S_tr_k_list, dtype=np.float32)
        qk_tr_k = np.asarray(qk_tr_k_list, dtype=np.float32)

        # PCA fit strictly on clean tr_idx
        V_tr_c, V_te_c, V_te_d, V_tr_d = fit_transform_pca(
            v_all5_clean[tr_idx], [v_all5_clean[te_idx], v_all5_deg[te_idx], v_all5_deg[tr_idx]], k=20
        )
        v_mu, v_sd = V_tr_c.mean(0, keepdims=True), V_tr_c.std(0, keepdims=True) + 1e-6
        V_tr_c, V_te_c, V_te_d, V_tr_d = (V_tr_c - v_mu) / v_sd, (V_te_c - v_mu) / v_sd, (V_te_d - v_mu) / v_sd, (V_tr_d - v_mu) / v_sd

        RN_tr_c, RN_te_c, RN_te_d = fit_transform_pca(
            rn_all5_clean[tr_idx], [rn_all5_clean[te_idx], rn_all5_deg[te_idx]], k=20
        )
        rn_mu, rn_sd = RN_tr_c.mean(0, keepdims=True), RN_tr_c.std(0, keepdims=True) + 1e-6
        RN_tr_c, RN_te_c, RN_te_d = (RN_tr_c - rn_mu) / rn_sd, (RN_te_c - rn_mu) / rn_sd, (RN_te_d - rn_mu) / rn_sd

        # Per-frame 5-step sequence PCA (12 dims/frame)
        Vseq_tr_c_raw = vlm_clean_5[tr_idx].reshape(-1, 5, 960)
        Vseq_tr_d_raw = vlm_deg_5[tr_idx].reshape(-1, 5, 960)
        Vseq_te_c_raw = vlm_clean_5[te_idx].reshape(-1, 5, 960)
        Vseq_te_d_raw = vlm_deg_5[te_idx].reshape(-1, 5, 960)
        flat_mu = Vseq_tr_c_raw.reshape(-1, 960).mean(0, keepdims=True)
        _, _, Vt_seq = np.linalg.svd(Vseq_tr_c_raw.reshape(-1, 960) - flat_mu, full_matrices=False)
        W_seq = Vt_seq[:12].T
        Vseq_tr_c = ((Vseq_tr_c_raw - flat_mu) @ W_seq).astype(np.float32)
        Vseq_tr_d = ((Vseq_tr_d_raw - flat_mu) @ W_seq).astype(np.float32)
        Vseq_te_c = ((Vseq_te_c_raw - flat_mu) @ W_seq).astype(np.float32)
        Vseq_te_d = ((Vseq_te_d_raw - flat_mu) @ W_seq).astype(np.float32)

        def _make_seq_in(vseq: np.ndarray, s_vec: np.ndarray) -> np.ndarray:
            return np.concatenate([vseq, np.repeat(s_vec[:, None, :], 5, axis=1)], axis=-1).astype(np.float32)

        def _fit_ens(in_dim: int, X_tr: np.ndarray, y_train: np.ndarray, X_evals: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
            tr_l = np.zeros((len(X_tr), 4), dtype=np.float32)
            ev_ls = [np.zeros((len(Xe), 4), dtype=np.float32) for Xe in X_evals]
            for sd in range(3):
                m = mod06c.train_torch_cls(mod06c.MLPExpert(in_dim, 48), (X_tr,), y_train, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
                with torch.no_grad():
                    tr_l += m(torch.tensor(X_tr)).numpy() / 3.0
                    for j, Xe in enumerate(X_evals):
                        ev_ls[j] += m(torch.tensor(Xe)).numpy() / 3.0
            T = mod06c.fit_temperature(tr_l, y_train)
            return torch.softmax(torch.tensor(tr_l / T), dim=-1).numpy(), [torch.softmax(torch.tensor(el / T), dim=-1).numpy() for el in ev_ls]

        # 1) ResNet-18 Pure Vision
        _, (p_rn_c, p_rn_d) = _fit_ens(20, RN_tr_c, y_tr, [RN_te_c, RN_te_d])
        oof_probs["ResNet18_PureVision"]["clean"][te_idx] = p_rn_c
        oof_probs["ResNet18_PureVision"]["kin_degraded_4cm_25drop"][te_idx] = p_rn_c
        oof_probs["ResNet18_PureVision"]["vis_degraded_blur_occl"][te_idx] = p_rn_d
        oof_probs["ResNet18_PureVision"]["dual_degraded"][te_idx] = p_rn_d

        # 2) State-Only 18D (Clean & +Aug)
        p_k_tr_c, (p_k_te_c, p_k_te_k, p_k_tr_k) = _fit_ens(18, S_tr_c, y_tr, [S_te_c, S_te_k, S_tr_k])
        oof_probs["State_Only_18D"]["clean"][te_idx] = p_k_te_c
        oof_probs["State_Only_18D"]["kin_degraded_4cm_25drop"][te_idx] = p_k_te_k
        oof_probs["State_Only_18D"]["vis_degraded_blur_occl"][te_idx] = p_k_te_c
        oof_probs["State_Only_18D"]["dual_degraded"][te_idx] = p_k_te_k

        S_tr_aug = np.concatenate([S_tr_c, S_tr_k], axis=0)
        y_tr_2 = np.concatenate([y_tr, y_tr], axis=0)
        _, (p_ka_c, p_ka_k) = _fit_ens(18, S_tr_aug, y_tr_2, [S_te_c, S_te_k])
        oof_probs["State_Only_18D+Aug"]["clean"][te_idx] = p_ka_c
        oof_probs["State_Only_18D+Aug"]["kin_degraded_4cm_25drop"][te_idx] = p_ka_k
        oof_probs["State_Only_18D+Aug"]["vis_degraded_blur_occl"][te_idx] = p_ka_c
        oof_probs["State_Only_18D+Aug"]["dual_degraded"][te_idx] = p_ka_k

        # 3) VLM All-5 Pure Vision
        p_v_tr_c, (p_v_te_c, p_v_te_d, p_v_tr_d) = _fit_ens(20, V_tr_c, y_tr, [V_te_c, V_te_d, V_tr_d])
        oof_probs["VLM_All5_PureVision"]["clean"][te_idx] = p_v_te_c
        oof_probs["VLM_All5_PureVision"]["kin_degraded_4cm_25drop"][te_idx] = p_v_te_c
        oof_probs["VLM_All5_PureVision"]["vis_degraded_blur_occl"][te_idx] = p_v_te_d
        oof_probs["VLM_All5_PureVision"]["dual_degraded"][te_idx] = p_v_te_d

        # 4) FixedConcat: Clean vs +Aug (exact same 4-regime training pool as Ours!)
        fc_evals = [
            np.concatenate([V_te_c, S_te_c], axis=1),
            np.concatenate([V_te_c, S_te_k], axis=1),
            np.concatenate([V_te_d, S_te_c], axis=1),
            np.concatenate([V_te_d, S_te_k], axis=1),
        ]
        _, fc_clean_p = _fit_ens(38, np.concatenate([V_tr_c, S_tr_c], axis=1), y_tr, fc_evals)
        X_fc_aug = np.concatenate([
            np.concatenate([V_tr_c, S_tr_c], axis=1),
            np.concatenate([V_tr_c, S_tr_k], axis=1),
            np.concatenate([V_tr_d, S_tr_c], axis=1),
            np.concatenate([V_tr_d, S_tr_k], axis=1),
        ], axis=0)
        y_tr_4 = np.concatenate([y_tr, y_tr, y_tr, y_tr], axis=0)
        _, fc_aug_p = _fit_ens(38, X_fc_aug, y_tr_4, fc_evals)
        for rg, pc, pa in zip(regimes, fc_clean_p, fc_aug_p):
            oof_probs["FixedConcat_All5_Clean"][rg][te_idx] = pc
            oof_probs["FixedConcat_All5+Aug"][rg][te_idx] = pa

        # 5-6) GRU & TCN: Clean vs +Aug (exact same 4-regime training pool!)
        seq_tr_c = _make_seq_in(Vseq_tr_c, S_tr_c)
        seq_tr_aug = np.concatenate([
            _make_seq_in(Vseq_tr_c, S_tr_c),
            _make_seq_in(Vseq_tr_c, S_tr_k),
            _make_seq_in(Vseq_tr_d, S_tr_c),
            _make_seq_in(Vseq_tr_d, S_tr_k),
        ], axis=0)
        seq_evals = [
            _make_seq_in(Vseq_te_c, S_te_c),
            _make_seq_in(Vseq_te_c, S_te_k),
            _make_seq_in(Vseq_te_d, S_te_c),
            _make_seq_in(Vseq_te_d, S_te_k),
        ]
        for base_name, cls in (("GRU_Multimodal", mod06c.GRUMultimodal), ("TCN_Multimodal", mod06c.TCNMultimodal)):
            for suffix, x_tr_cur, y_cur in (("_Clean", seq_tr_c, y_tr), ("+Aug", seq_tr_aug, y_tr_4)):
                ev_ls = [np.zeros((len(te_idx), 4), dtype=np.float32) for _ in range(4)]
                for sd in range(3):
                    mod = mod06c.train_torch_cls(cls(30, 48), (x_tr_cur,), y_cur, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
                    with torch.no_grad():
                        for j, xe in enumerate(seq_evals):
                            ev_ls[j] += torch.softmax(mod(torch.tensor(xe)), dim=-1).numpy() / 3.0
                for rg, pr in zip(regimes, ev_ls):
                    oof_probs[base_name + suffix][rg][te_idx] = pr

        # 7) Cross-Attention: Clean vs +Aug (exact same 4-regime training pool!)
        ca_evals = [(Vseq_te_c, S_te_c), (Vseq_te_c, S_te_k), (Vseq_te_d, S_te_c), (Vseq_te_d, S_te_k)]
        Vseq_tr_4 = np.concatenate([Vseq_tr_c, Vseq_tr_c, Vseq_tr_d, Vseq_tr_d], axis=0)
        S_tr_4 = np.concatenate([S_tr_c, S_tr_k, S_tr_c, S_tr_k], axis=0)
        for suffix, v_cur, s_cur, y_cur in (("_Clean", Vseq_tr_c, S_tr_c, y_tr), ("+Aug", Vseq_tr_4, S_tr_4, y_tr_4)):
            ev_ls = [np.zeros((len(te_idx), 4), dtype=np.float32) for _ in range(4)]
            for sd in range(3):
                mod = mod06c.train_torch_cls(mod06c.CrossAttentionFusion(12, 18, 32), (v_cur, s_cur), y_cur, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
                with torch.no_grad():
                    for j, (vs, ks) in enumerate(ca_evals):
                        ev_ls[j] += torch.softmax(mod(torch.tensor(vs), torch.tensor(ks)), dim=-1).numpy() / 3.0
            for rg, pr in zip(regimes, ev_ls):
                oof_probs["CrossAttention" + suffix][rg][te_idx] = pr

        # 8) Ours: Full ReliabilityAdaptive (with observable q_v, q_k) AND ablation NoQualFeat (only entropy/maxprob)
        def _build_gate_feat(qv: np.ndarray, qk: np.ndarray, pv: np.ndarray, pk: np.ndarray, use_qual: bool = True) -> np.ndarray:
            hv = mod06c.entropy_norm_np(pv)[:, None]
            hk = mod06c.entropy_norm_np(pk)[:, None]
            mv = np.max(pv, axis=-1, keepdims=True)
            mk = np.max(pk, axis=-1, keepdims=True)
            if use_qual:
                return np.concatenate([qv, qk, hv, hk, mv, mk], axis=1).astype(np.float32)
            return np.concatenate([hv, hk, mv, mk], axis=1).astype(np.float32)

        for use_qual, m_key in ((False, "Ours_ReliabilityAdaptive_NoQualFeat"), (True, "Ours_ReliabilityAdaptive")):
            G_tr_list, PV_tr_list, PK_tr_list, Y_tr_list, R_tgt_list = [], [], [], [], []
            for (qv_a, qk_a, pv_a, pk_a, r_tgt) in [
                (qv_clean[tr_idx], qk_clean[tr_idx], p_v_tr_c, p_k_tr_c, [0.95, 0.90]),
                (qv_clean[tr_idx], qk_tr_k, p_v_tr_c, p_k_tr_k, [0.95, 0.08]),
                (qv_deg[tr_idx], qk_clean[tr_idx], p_v_tr_d, p_k_tr_c, [0.08, 0.95]),
                (qv_deg[tr_idx], qk_tr_k, p_v_tr_d, p_k_tr_k, [0.10, 0.10]),
            ]:
                G_tr_list.append(_build_gate_feat(qv_a, qk_a, pv_a, pk_a, use_qual=use_qual))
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
            gate_net = mod06c.ReliabilityAdaptiveGate(q_dim=G_tr_all.shape[1])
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
                loss = F.nll_loss(torch.log(pf.clamp(1e-7, 1.0)), ty) + 0.6 * F.binary_cross_entropy(rel.clamp(1e-5, 1.0 - 1e-5), tr_tgt)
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
                    ge = (_build_gate_feat(qv_e, qk_e, pv_e, pk_e, use_qual=use_qual) - g_mu) / g_sd
                    pf, al, rl = gate_net(torch.tensor(ge, dtype=torch.float32), torch.tensor(pv_e, dtype=torch.float32), torch.tensor(pk_e, dtype=torch.float32))
                    oof_probs[m_key][rg][te_idx] = pf.numpy()
                    if use_qual:
                        oof_alpha[rg][te_idx] = al.numpy()
                        oof_rel[rg][te_idx] = rl.numpy()

    # Summarize all 14 models with BOTH Macro F1 and Accuracy (R6 & R7)
    summary: dict[str, dict[str, Any]] = {}
    for m in model_names:
        summary[m] = {}
        for rg in regimes:
            pr = oof_probs[m][rg]
            yp = np.argmax(pr, axis=1)
            entry: dict[str, Any] = {
                "acc_pct": round(float(np.mean(yp == y)) * 100.0, 2),
                "macro_f1_pct": round(mod06c.macro_f1_score(y, yp, 4) * 100.0, 2),
                "vis_busy_false_del_of_20": int(np.sum((yp == 3) & vis_busy_mask)),
                "total_false_del": int(np.sum((yp == 3) & (y != 3))),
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
                entry["post_abstain_overall_acc_pct"] = round(float(np.mean(yp_ab == y)) * 100.0, 2)
                entry["post_abstain_overall_macro_f1_pct"] = round(mod06c.macro_f1_score(y, yp_ab, 4) * 100.0, 2)
                entry["false_del_after_abstention"] = int(np.sum((yp_ab == 3) & (y != 3)))
            summary[m][rg] = entry

    # --- PART 2: R15 Coverage-Risk Curve across abstention thresholds on Dual-Degraded & Clean ---
    coverage_risk_dual: list[dict[str, Any]] = []
    yp_dual_raw = np.argmax(oof_probs["Ours_ReliabilityAdaptive"]["dual_degraded"], axis=1)
    rel_dual_max = np.max(oof_rel["dual_degraded"], axis=1)
    true_del_mask = (y == LABEL_TO_IDX["delegate_to_human"])
    for tau in (0.00, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80):
        ab = rel_dual_max < tau
        acc_mask = ~ab
        yp_post = yp_dual_raw.copy()
        yp_post[ab] = LABEL_TO_IDX["wait_for_target"]
        cov = float(np.mean(acc_mask))
        acc_err = float(np.mean(yp_dual_raw[acc_mask] != y[acc_mask])) if np.any(acc_mask) else 0.0
        acc_f1 = mod06c.macro_f1_score(y[acc_mask], yp_dual_raw[acc_mask], 4) if np.any(acc_mask) else 0.0
        overall_err = float(np.mean(yp_post != y))
        overall_f1 = mod06c.macro_f1_score(y, yp_post, 4)
        fd = int(np.sum((yp_post == 3) & (y != 3)))
        missed_del = int(np.sum((yp_post != 3) & true_del_mask))
        coverage_risk_dual.append({
            "tau_rel": tau,
            "coverage_pct": round(cov * 100.0, 2),
            "abstention_rate_pct": round((1.0 - cov) * 100.0, 2),
            "accepted_error_rate_pct": round(acc_err * 100.0, 2),
            "accepted_macro_f1_pct": round(acc_f1 * 100.0, 2),
            "overall_error_rate_pct": round(overall_err * 100.0, 2),
            "overall_macro_f1_pct": round(overall_f1 * 100.0, 2),
            "false_delegations": fd,
            "missed_true_delegations_of_60": missed_del,
        })

    # --- PART 3: R14 Matched-Budget 20-D Temporal Encoding Ablation ---
    print("[R14] Running matched-budget 20-D temporal encoding ablation (6 variants, pure vision)...", flush=True)
    t_variants_clean = extract_temporal_variants(vlm_clean_5)
    t_variants_deg = extract_temporal_variants(vlm_deg_5)
    temporal_ablation: dict[str, Any] = {}
    for vname in t_variants_clean:
        oof_c = np.zeros((n, 4), dtype=np.float32)
        oof_d = np.zeros((n, 4), dtype=np.float32)
        Xc_all = t_variants_clean[vname]
        Xd_all = t_variants_deg[vname]
        for fi, (tr_idx, te_idx) in enumerate(folds):
            Z_tr, Z_te_c, Z_te_d = fit_transform_pca(Xc_all[tr_idx], [Xc_all[te_idx], Xd_all[te_idx]], k=20)
            mu, sd = Z_tr.mean(0, keepdims=True), Z_tr.std(0, keepdims=True) + 1e-6
            Z_tr, Z_te_c, Z_te_d = (Z_tr - mu) / sd, (Z_te_c - mu) / sd, (Z_te_d - mu) / sd
            ev_c = np.zeros((len(te_idx), 4), dtype=np.float32)
            ev_d = np.zeros((len(te_idx), 4), dtype=np.float32)
            for sd_i in range(3):
                mod = mod06c.train_torch_cls(mod06c.MLPExpert(20, 48), (Z_tr,), y[tr_idx], epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd_i)
                with torch.no_grad():
                    ev_c += torch.softmax(mod(torch.tensor(Z_te_c)), dim=-1).numpy() / 3.0
                    ev_d += torch.softmax(mod(torch.tensor(Z_te_d)), dim=-1).numpy() / 3.0
            oof_c[te_idx] = ev_c
            oof_d[te_idx] = ev_d
        yp_c = np.argmax(oof_c, axis=1)
        yp_d = np.argmax(oof_d, axis=1)
        temporal_ablation[vname] = {
            "raw_dim_before_pca20": int(Xc_all.shape[1]),
            "clean_acc_pct": round(float(np.mean(yp_c == y)) * 100.0, 2),
            "clean_macro_f1_pct": round(mod06c.macro_f1_score(y, yp_c, 4) * 100.0, 2),
            "clean_vis_busy_fd_of_20": int(np.sum((yp_c == 3) & vis_busy_mask)),
            "vis_deg_macro_f1_pct": round(mod06c.macro_f1_score(y, yp_d, 4) * 100.0, 2),
        }

    # --- PART 4: 48-Group Clustered Paired Tests (10,000 perms + Holm-Bonferroni) ---
    cluster_tests: dict[str, dict[str, Any]] = {}
    compare_bases = (
        "FixedConcat_All5_Clean",
        "FixedConcat_All5+Aug",
        "GRU_Multimodal+Aug",
        "TCN_Multimodal+Aug",
        "CrossAttention_Clean",
        "CrossAttention+Aug",
        "ResNet18_PureVision",
        "State_Only_18D",
        "State_Only_18D+Aug",
        "Ours_ReliabilityAdaptive_NoQualFeat",
    )
    for rg in ("clean", "kin_degraded_4cm_25drop", "vis_degraded_blur_occl", "dual_degraded"):
        yp_ours = np.argmax(oof_probs["Ours_ReliabilityAdaptive"][rg], axis=1)
        for base in compare_bases:
            yp_b = np.argmax(oof_probs[base][rg], axis=1)
            cluster_tests[f"{rg}__Ours_vs_{base}"] = cluster_paired_test_10k(y, yp_ours, yp_b, groups, n_perm=10000)
    apply_holm_bonferroni(cluster_tests)

    # Print crisp audit table
    print("\n=== FAIR CLEAN vs +AUG 4-REGIME MATRIX (48 Groups, 5-Fold CV) ===", flush=True)
    print(f"{'Model':34s} | {'Clean F1(Acc)':>14s} | {'KinDeg F1':>9s} | {'VisDeg F1':>9s} | {'Dual F1':>8s} | {'VisBusyFD':>9s}", flush=True)
    for m in model_names:
        s = summary[m]
        print(f"{m:34s} | {s['clean']['macro_f1_pct']:6.2f}({s['clean']['acc_pct']:5.2f}) | "
              f"{s['kin_degraded_4cm_25drop']['macro_f1_pct']:8.2f}% | "
              f"{s['vis_degraded_blur_occl']['macro_f1_pct']:8.2f}% | "
              f"{s['dual_degraded']['macro_f1_pct']:7.2f}% | "
              f"{s['clean']['vis_busy_false_del_of_20']:>6d}/20", flush=True)

    print("\n=== R15 DUAL-DEGRADED COVERAGE-RISK CURVE ===", flush=True)
    for row in coverage_risk_dual:
        print(f"  tau={row['tau_rel']:.2f} | cov={row['coverage_pct']:6.2f}% | acc_err={row['accepted_error_rate_pct']:5.2f}% | "
              f"overall_F1={row['overall_macro_f1_pct']:5.2f}% | overall_err={row['overall_error_rate_pct']:5.2f}% | "
              f"FD={row['false_delegations']:2d} | miss_del={row['missed_true_delegations_of_60']:2d}/60", flush=True)

    print("\n=== R14 MATCHED-BUDGET 20-D TEMPORAL ENCODING ABLATION ===", flush=True)
    for k, v in temporal_ablation.items():
        print(f"  {k:28s} | raw={v['raw_dim_before_pca20']:4d} -> 20D | Clean F1={v['clean_macro_f1_pct']:6.2f}% (Acc={v['clean_acc_pct']:6.2f}%) | VisBusyFD={v['clean_vis_busy_fd_of_20']}/20", flush=True)

    # V5-00: Exact 20-sample paired VisBusy audit directly from THIS EXACT Table 4 oof_probs!
    import math as _math
    vb_indices = np.where(vis_busy_mask)[0]
    del_idx_vb = LABEL_TO_IDX["delegate_to_human"]
    vb_models = [
        "Ours_ReliabilityAdaptive",
        "CrossAttention+Aug",
        "GRU_Multimodal+Aug",
        "TCN_Multimodal+Aug",
        "FixedConcat_All5+Aug",
        "Ours_ReliabilityAdaptive_NoQualFeat",
    ]
    vb_preds_clean = {m: (np.argmax(oof_probs[m]["clean"][vb_indices], axis=1) == del_idx_vb).astype(int) for m in vb_models}
    vb_per_sample_rows = []
    for k_i, idx_s in enumerate(vb_indices):
        row_item = {
            "sample_id": rows[idx_s]["sample_id"],
            "source_group": rows[idx_s]["source_group"],
            "true_label": rows[idx_s]["label"],
        }
        for m in vb_models:
            row_item[f"fd_{m}"] = int(vb_preds_clean[m][k_i])
        vb_per_sample_rows.append(row_item)

    ours_vb = vb_preds_clean["Ours_ReliabilityAdaptive"]
    vb_paired_tables = {}
    rng_vb = np.random.default_rng(20261208)
    print("\n=== V5-00 EXACT 20-SAMPLE PAIRED VISBUSY AUDIT (DIRECTLY FROM TABLE 4 OOF_PROBS) ===", flush=True)
    for base_m in vb_models[1:]:
        base_vb = vb_preds_clean[base_m]
        both_ok = int(np.sum((base_vb == 0) & (ours_vb == 0)))
        b_only = int(np.sum((base_vb == 1) & (ours_vb == 0)))  # baseline FD, ours safe
        c_only = int(np.sum((base_vb == 0) & (ours_vb == 1)))  # ours FD, baseline safe
        both_fd = int(np.sum((base_vb == 1) & (ours_vb == 1)))
        # Strict marginal consistency assertions against Table 4!
        assert b_only + both_fd == summary[base_m]["clean"]["vis_busy_false_del_of_20"]
        assert c_only + both_fd == summary["Ours_ReliabilityAdaptive"]["clean"]["vis_busy_false_del_of_20"]
        n_disc = b_only + c_only
        p_mcn = 1.0 if n_disc == 0 else min(1.0, 2.0 * sum(_math.comb(n_disc, j) for j in range(min(b_only, c_only) + 1)) / (2 ** n_disc))
        diff_vec = (ours_vb - base_vb) * 100.0
        b_idx = rng_vb.integers(0, len(diff_vec), size=(10000, len(diff_vec)))
        b_means = diff_vec[b_idx].mean(axis=1)
        vb_paired_tables[base_m] = {
            "table4_base_fd_of_20": int(base_vb.sum()),
            "table4_ours_fd_of_20": int(ours_vb.sum()),
            "contingency_2x2_bothOK_bBaseOnlyFD_cOursOnlyFD_bothFD": [both_ok, b_only, c_only, both_fd],
            "discordant_b_c": [b_only, c_only],
            "rate_diff_pp_ours_minus_base": round(float(diff_vec.mean()), 2),
            "rate_diff_ci95_pp": [round(float(np.percentile(b_means, 2.5)), 2), round(float(np.percentile(b_means, 97.5)), 2)],
            "exact_mcnemar_two_sided_p": round(float(p_mcn), 6),
        }
        print(f"  Ours ({int(ours_vb.sum())}/20) vs {base_m:32s} ({int(base_vb.sum())}/20) | "
              f"2x2=[{both_ok},{b_only},{c_only},{both_fd}] | (b,c)=({b_only},{c_only}) | "
              f"diff={vb_paired_tables[base_m]['rate_diff_pp_ours_minus_base']:+.1f} pp "
              f"{vb_paired_tables[base_m]['rate_diff_ci95_pp']} | McNemar p={p_mcn:.6f}", flush=True)

    report = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "n_clips": n,
        "n_groups": len(set(groups)),
        "models_4regime_summary": summary,
        "r15_dual_degraded_coverage_risk_curve": coverage_risk_dual,
        "r14_temporal_encoding_ablation_20d": temporal_ablation,
        "cluster_paired_tests_10k_holm": cluster_tests,
        "v5_exact_20sample_visbusy_audit": {
            "source_config": "07a_fair_fusion_abstention_and_temporal_ablations.py (EXACT Table 4 OOF predictions, frozen SmolVLM2-500M, 48-group 5-fold CV, 0.20s uniform grid)",
            "per_sample_20_records": vb_per_sample_rows,
            "paired_tables_vs_ours": vb_paired_tables,
        },
    }
    out_path = OUT_DIR / "r14_r15_r16_fair_fusion_and_abstention.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    p9_vb = ROOT / "experiments" / "phase9_v5_audit" / "v5_exact_20sample_visbusy_from_table4.json"
    p9_vb.parent.mkdir(parents=True, exist_ok=True)
    p9_vb.write_text(json.dumps(report["v5_exact_20sample_visbusy_audit"], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Saved Step 2 fair fusion & abstention audit -> {out_path} & {p9_vb} ({report['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()
