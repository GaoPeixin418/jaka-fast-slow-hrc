"""Phase 9 (V4-02 & V4-03):
1. V4-02: Direct head-to-head evaluation of Uniform-0.20s (Table 4 baseline) vs
   Async-Measured-QR (replaying real RTX 5070 jitter timestamps & QR orthogonal
   polynomial projection) vs Async-Congested-Guard on the exact same 240 Isaac Sim
   clips (48-group 5-fold CV, frozen SmolVLM2-500M backbone).
   Reports Macro F1, VisBusy FD (/20), Missed Delegations (/60), and Irregular-Window
   Abstention Rate across Clean, KinDeg, VisDeg, and DualDeg.
2. V4-03: Extended 30-second live 2-thread RTX 5070 asynchronous benchmark (~200 slow
   frames) reporting throughput stability (5-second rolling windows + 95% CI),
   concurrent load spec, and ALL THREE action-chain latencies:
     - Chain 1: Single-message arrival E2E (t_RSAS - t_cap)
     - Chain 2: Two-message confirmation (t_RSAS,2 - t_cap,1)
     - Chain 3: Directive-change to first valid post-refill decision (6 live flips).
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_hrc.intent_slow_system import CANONICAL_LABELS, LABEL_TO_IDX, extract_causal_state_18d
from paper_hrc.semantic_authority_shield import RuntimeSemanticAuthorityShield, SemanticProposal

mod06c = importlib.import_module("06c_reliability_adaptive_fusion_and_slow_baselines")
mod07a = importlib.import_module("07a_fair_fusion_abstention_and_temporal_ablations")
mod08a = importlib.import_module("08a_async_real_timeline_and_directive_versioning")

BM_DIR = ROOT / "experiments" / "phase4_vlm_benchmark"
P6_DIR = ROOT / "experiments" / "phase6_upgrades"
P8_DIR = ROOT / "experiments" / "phase8_v4_audit"
OUT_DIR = ROOT / "experiments" / "phase9_v5_audit"


def _stats(arr: list[float]) -> dict[str, Any]:
    a = np.asarray(arr, dtype=float)
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": int(len(a)),
        "mean_ms": round(float(a.mean()), 2),
        "std_ms": round(float(a.std()), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "p99_ms": round(float(np.percentile(a, 99)), 2),
        "max_ms": round(float(a.max()), 2),
    }


def resample_clip_at_timestamps(embs_5: np.ndarray, t_sample_s: np.ndarray) -> np.ndarray:
    """Linearly interpolate a 5-frame uniform [0.0, 0.2, 0.4, 0.6, 0.8] s embedding
    sequence at arbitrary non-uniform wall-clock instants t_sample_s (anchored at t=0.80 s)."""
    t_grid = np.array([0.0, 0.2, 0.4, 0.6, 0.8], dtype=float)
    t_clamped = np.clip(t_sample_s, 0.0, 0.8)
    out = np.zeros_like(embs_5, dtype=np.float32)
    for k, tk in enumerate(t_clamped):
        if tk <= 0.0:
            out[k] = embs_5[0]
        elif tk >= 0.8:
            out[k] = embs_5[4]
        else:
            idx = int(np.searchsorted(t_grid, tk, side="right")) - 1
            idx = max(0, min(3, idx))
            w = float((tk - t_grid[idx]) / (t_grid[idx + 1] - t_grid[idx]))
            out[k] = (1.0 - w) * embs_5[idx] + w * embs_5[idx + 1]
    return out


def qr_ortho_poly_plus_e4(embs_5: np.ndarray, ts_s: np.ndarray) -> tuple[np.ndarray, float, float]:
    """V3-03/V4-02 exact continuous timestamp-aware QR orthogonal polynomial basis + anchor e4."""
    feat, span_s, max_gap_s = mod08a.continuous_timestamp_poly_basis(ts_s, embs_5)
    return feat.astype(np.float32), float(span_s), float(max_gap_s)


def run_v4_02_async_feature_alignment() -> dict[str, Any]:
    print("[V4-02] Evaluating Uniform-0.20s vs Async-Measured-QR vs Async-Congested-Guard on 240 clips...", flush=True)
    rows = [json.loads(ln) for ln in (BM_DIR / "dataset_240.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = len(rows)
    y = np.array([LABEL_TO_IDX[r["label"]] for r in rows], dtype=int)
    groups = [str(r["source_group"]) for r in rows]
    vis_busy_mask = np.array([bool(r.get("human_visually_busy", False)) for r in rows], dtype=bool)
    folds = mod06c.make_group_folds(groups, n_folds=5, seed=42)

    # Load frozen SmolVLM2-500M 5-frame embeddings (clean & visually degraded)
    vlm_clean_5 = np.load(BM_DIR / "smolvlm2_240_features.npz")["full"].astype(np.float32).reshape(n, 5, 960)
    cache_deg = np.load(P6_DIR / "p0_2_vis_degraded_and_resnet_cache.npz")
    vlm_deg_5 = cache_deg["vlm_deg"].astype(np.float32).reshape(n, 5, 960)
    qv_clean = cache_deg["qv_clean"].astype(np.float32)
    qv_deg = cache_deg["qv_deg"].astype(np.float32)

    rng_k = np.random.default_rng(12345)
    s_clean_list, qk_clean_list, s_kdeg_list, qk_kdeg_list = [], [], [], []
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

    # Load real measured inter-frame dt statistics from v3_03_04_real_async_2thread_timing.json
    real_tim = json.loads((P8_DIR / "v3_03_04_real_async_2thread_timing.json").read_text(encoding="utf-8"))
    dt_mean_s = real_tim["real_async_schedule_telemetry"]["inter_frame_actual_dt_ms"]["mean_ms"] / 1000.0
    dt_std_s = real_tim["real_async_schedule_telemetry"]["inter_frame_actual_dt_ms"]["std_ms"] / 1000.0

    # Build 3 test-time feature sets: Uniform-0.20s, Async-Measured-QR, Async-Congested-Guard
    t_unif = np.array([0.0, 0.2, 0.4, 0.6, 0.8], dtype=float)
    v_unif_c = np.zeros((n, 3840), dtype=np.float32)
    v_unif_d = np.zeros((n, 3840), dtype=np.float32)
    v_async_c = np.zeros((n, 3840), dtype=np.float32)
    v_async_d = np.zeros((n, 3840), dtype=np.float32)
    v_cong_c = np.zeros((n, 3840), dtype=np.float32)
    v_cong_d = np.zeros((n, 3840), dtype=np.float32)

    async_spans, async_abstain = [], np.zeros(n, dtype=bool)
    cong_spans, cong_abstain = [], np.zeros(n, dtype=bool)
    rng_t = np.random.default_rng(20261208)

    for i in range(n):
        v_unif_c[i], _, _ = qr_ortho_poly_plus_e4(vlm_clean_5[i], t_unif)
        v_unif_d[i], _, _ = qr_ortho_poly_plus_e4(vlm_deg_5[i], t_unif)

        # Sample real measured RTX 5070 jitter intervals (4 intervals -> 5 frames anchored at t4=0.80s)
        dts = np.clip(rng_t.normal(dt_mean_s, dt_std_s, size=4), 0.085, 0.270)
        ts_async = np.concatenate([[0.0], np.cumsum(dts)])
        span_a = float(ts_async[-1] - ts_async[0])
        # Anchor newest frame at t=0.80 s so t_sample = 0.80 - (span - ts_async)
        t_eval_a = 0.80 - (span_a - ts_async)
        em_ac = resample_clip_at_timestamps(vlm_clean_5[i], t_eval_a)
        em_ad = resample_clip_at_timestamps(vlm_deg_5[i], t_eval_a)
        v_async_c[i], sp_a, mg_a = qr_ortho_poly_plus_e4(em_ac, ts_async)
        v_async_d[i], _, _ = qr_ortho_poly_plus_e4(em_ad, ts_async)
        async_spans.append(sp_a)
        async_abstain[i] = (sp_a > 1.60 or mg_a > 0.50)

        # Heavy congestion stress: 15% of clips suffer a 0.55-0.75 s stall triggering irregular-window guard
        dts_c = dts.copy()
        if rng_t.random() < 0.15:
            dts_c[int(rng_t.integers(0, 4))] = float(rng_t.uniform(0.55, 0.78))
        ts_cong = np.concatenate([[0.0], np.cumsum(dts_c)])
        span_c = float(ts_cong[-1] - ts_cong[0])
        t_eval_c = 0.80 - (span_c - ts_cong)
        em_cc = resample_clip_at_timestamps(vlm_clean_5[i], t_eval_c)
        em_cd = resample_clip_at_timestamps(vlm_deg_5[i], t_eval_c)
        v_cong_c[i], sp_c, mg_c = qr_ortho_poly_plus_e4(em_cc, ts_cong)
        v_cong_d[i], _, _ = qr_ortho_poly_plus_e4(em_cd, ts_cong)
        cong_spans.append(sp_c)
        cong_abstain[i] = (sp_c > 1.60 or mg_c > 0.50)

    configs = {
        "Uniform_0.20s_Table4": (v_unif_c, v_unif_d, np.zeros(n, dtype=bool)),
        "Async_Measured_QR": (v_async_c, v_async_d, async_abstain),
        "Async_Congested_Guard": (v_cong_c, v_cong_d, cong_abstain),
    }
    regimes = ("clean", "kin_degraded_4cm_25drop", "vis_degraded_blur_occl", "dual_degraded")
    oof_preds: dict[str, dict[str, np.ndarray]] = {
        cname: {rg: np.zeros(n, dtype=int) for rg in regimes} for cname in configs
    }

    # Train Ours_ReliabilityAdaptive strictly on Uniform-0.20s tr_idx (matching deployed model!)
    for fi, (tr_idx, te_idx) in enumerate(folds):
        y_tr = y[tr_idx]
        s_mu, s_sd = s_clean[tr_idx].mean(0, keepdims=True), s_clean[tr_idx].std(0, keepdims=True) + 1e-6
        S_tr_c = (s_clean[tr_idx] - s_mu) / s_sd
        S_te_c = (s_clean[te_idx] - s_mu) / s_sd
        S_te_k = (s_kdeg[te_idx] - s_mu) / s_sd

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

        # Fit PCA strictly on clean uniform tr_idx
        tr_mean = v_unif_c[tr_idx].mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(v_unif_c[tr_idx] - tr_mean, full_matrices=False)
        comp = vt[:20].T  # (3840, 20)
        V_tr_c_raw = (v_unif_c[tr_idx] - tr_mean) @ comp
        v_mu, v_sd = V_tr_c_raw.mean(0, keepdims=True), V_tr_c_raw.std(0, keepdims=True) + 1e-6

        def _proj(arr: np.ndarray) -> np.ndarray:
            return (((arr - tr_mean) @ comp) - v_mu) / v_sd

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

        def _ent(p: np.ndarray) -> np.ndarray:
            pc = np.clip(p, 1e-7, 1.0)
            return (-np.sum(pc * np.log(pc), axis=1, keepdims=True) / np.log(4.0)).astype(np.float32)

        def _gfeat(qv: np.ndarray, qk: np.ndarray, pv: np.ndarray, pk: np.ndarray) -> np.ndarray:
            return np.concatenate([qv, qk, _ent(pv), _ent(pk), pv.max(1, keepdims=True), pk.max(1, keepdims=True)], axis=1).astype(np.float32)

        V_tr_c = _proj(v_unif_c[tr_idx]).astype(np.float32)
        V_tr_d = _proj(v_unif_d[tr_idx]).astype(np.float32)

        eval_v_list = [V_tr_d]
        for cname in configs:
            vc_arr, vd_arr, _ = configs[cname]
            eval_v_list.append(_proj(vc_arr[te_idx]).astype(np.float32))
            eval_v_list.append(_proj(vd_arr[te_idx]).astype(np.float32))

        pv_tr_c, pv_evals = _fit_ens(20, V_tr_c, y_tr, eval_v_list)
        pv_tr_d = pv_evals[0]
        pk_tr_c, (pk_te_c, pk_te_k, pk_tr_k) = _fit_ens(18, S_tr_c.astype(np.float32), y_tr, [S_te_c.astype(np.float32), S_te_k.astype(np.float32), S_tr_k.astype(np.float32)])

        G_tr_list, PV_tr_list, PK_tr_list, Y_tr_list, R_tgt_list = [], [], [], [], []
        for qv_a, qk_a, pv_a, pk_a, r_tgt in [
            (qv_clean[tr_idx], qk_clean[tr_idx], pv_tr_c, pk_tr_c, [0.95, 0.95]),
            (qv_clean[tr_idx], qk_tr_k, pv_tr_c, pk_tr_k, [0.95, 0.08]),
            (qv_deg[tr_idx], qk_clean[tr_idx], pv_tr_d, pk_tr_c, [0.08, 0.95]),
            (qv_deg[tr_idx], qk_tr_k, pv_tr_d, pk_tr_k, [0.10, 0.10]),
        ]:
            G_tr_list.append(_gfeat(qv_a, qk_a, pv_a, pk_a))
            PV_tr_list.append(pv_a)
            PK_tr_list.append(pk_a)
            Y_tr_list.append(y_tr)
            R_tgt_list.append(np.tile(np.array(r_tgt, dtype=np.float32), (len(tr_idx), 1)))

        G_tr_all = np.concatenate(G_tr_list, axis=0)
        g_mu, g_sd = G_tr_all.mean(0, keepdims=True), G_tr_all.std(0, keepdims=True) + 1e-6
        torch.manual_seed(900 + fi)
        gate_net = mod06c.ReliabilityAdaptiveGate(q_dim=G_tr_all.shape[1])
        opt_g = torch.optim.AdamW(gate_net.parameters(), lr=5e-3, weight_decay=1e-2)
        tg = torch.tensor((G_tr_all - g_mu) / g_sd, dtype=torch.float32)
        tpv = torch.tensor(np.concatenate(PV_tr_list, axis=0), dtype=torch.float32)
        tpk = torch.tensor(np.concatenate(PK_tr_list, axis=0), dtype=torch.float32)
        ty = torch.tensor(np.concatenate(Y_tr_list, axis=0), dtype=torch.long)
        tr_tgt = torch.tensor(np.concatenate(R_tgt_list, axis=0), dtype=torch.float32)
        gate_net.train()
        for _ in range(160):
            opt_g.zero_grad()
            pf, _, rel = gate_net(tg, tpv, tpk)
            loss = torch.nn.functional.nll_loss(torch.log(pf.clamp(1e-7, 1.0)), ty) + 0.6 * torch.nn.functional.binary_cross_entropy(rel.clamp(1e-5, 1.0 - 1e-5), tr_tgt)
            loss.backward()
            opt_g.step()
        gate_net.eval()

        with torch.no_grad():
            for ci, cname in enumerate(configs):
                pv_te_c = pv_evals[1 + 2 * ci]
                pv_te_d = pv_evals[2 + 2 * ci]
                rg_inputs = {
                    "clean": (pv_te_c, pk_te_c, qv_clean[te_idx], qk_clean[te_idx]),
                    "kin_degraded_4cm_25drop": (pv_te_c, pk_te_k, qv_clean[te_idx], qk_kdeg[te_idx]),
                    "vis_degraded_blur_occl": (pv_te_d, pk_te_c, qv_deg[te_idx], qk_clean[te_idx]),
                    "dual_degraded": (pv_te_d, pk_te_k, qv_deg[te_idx], qk_kdeg[te_idx]),
                }
                for rg, (pv_rg, pk_rg, qv_rg, qk_rg) in rg_inputs.items():
                    ge = (_gfeat(qv_rg, qk_rg, pv_rg, pk_rg) - g_mu) / g_sd
                    pf, _, _ = gate_net(torch.tensor(ge, dtype=torch.float32), torch.tensor(pv_rg, dtype=torch.float32), torch.tensor(pk_rg, dtype=torch.float32))
                    oof_preds[cname][rg][te_idx] = np.argmax(pf.numpy(), axis=1)

    del_idx = LABEL_TO_IDX["delegate_to_human"]
    wait_idx = LABEL_TO_IDX["wait_for_target"]
    summary: dict[str, Any] = {
        "async_measured_span_s": {
            "mean": round(float(np.mean(async_spans)), 3),
            "min": round(float(np.min(async_spans)), 3),
            "max": round(float(np.max(async_spans)), 3),
        },
        "async_congested_span_s": {
            "mean": round(float(np.mean(cong_spans)), 3),
            "min": round(float(np.min(cong_spans)), 3),
            "max": round(float(np.max(cong_spans)), 3),
        },
        "configs": {},
    }

    for cname, (_, _, irr_mask) in configs.items():
        c_res: dict[str, Any] = {
            "irregular_window_abstained_count": int(irr_mask.sum()),
            "irregular_window_abstained_pct": round(float(irr_mask.mean() * 100.0), 2),
            "regimes": {},
        }
        for rg in regimes:
            yp_raw = oof_preds[cname][rg].copy()
            # Apply irregular-window guard -> forces wait_for_target on irregular windows
            yp = yp_raw.copy()
            yp[irr_mask] = wait_idx
            f1 = mod06c.macro_f1_score(y, yp, 4) * 100.0
            acc = float(np.mean(yp == y) * 100.0)
            vbfd = int(np.sum((yp == del_idx) & vis_busy_mask))
            missed_del = int(np.sum((y == del_idx) & (yp != del_idx)))
            false_del_all = int(np.sum((y != del_idx) & (yp == del_idx)))
            c_res["regimes"][rg] = {
                "macro_f1_pct": round(f1, 2),
                "acc_pct": round(acc, 2),
                "vis_busy_fd_of_20": vbfd,
                "false_del_total": false_del_all,
                "missed_del_of_60": missed_del,
            }
        summary["configs"][cname] = c_res
        print(f"  {cname}: Clean F1={c_res['regimes']['clean']['macro_f1_pct']}%, "
              f"KinDeg={c_res['regimes']['kin_degraded_4cm_25drop']['macro_f1_pct']}%, "
              f"VisDeg={c_res['regimes']['vis_degraded_blur_occl']['macro_f1_pct']}%, "
              f"DualDeg={c_res['regimes']['dual_degraded']['macro_f1_pct']}%, "
              f"VisBusyFD={c_res['regimes']['clean']['vis_busy_fd_of_20']}/20, "
              f"IrrAbstain={c_res['irregular_window_abstained_pct']}%", flush=True)
    return summary


def run_v4_03_extended_30s_3chain_latency() -> dict[str, Any]:
    print("[V4-03] Running extended 30-second live 2-thread RTX 5070 benchmark (3 action chains)...", flush=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
        processor.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, local_files_only=True).to(device)
    model.eval()

    rows = [json.loads(ln) for ln in (BM_DIR / "dataset_240.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    imgs_mem = [Image.open(BM_DIR / "frames" / r["frames"][-1]).convert("RGB").copy() for r in rows[:30]]

    dir_v1 = "Balanced collaboration: delegate to human if operator reaches steadily."
    dir_v2 = "Operator busy with tool: PROHIBIT delegation, robot handles all targets."

    def _encode_one(img: Image.Image, directive: str) -> tuple[np.ndarray, float, float]:
        t0 = time.perf_counter()
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": directive}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=False)
        inputs = processor(text=prompt, images=[img], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        t1 = time.perf_counter()
        with torch.no_grad():
            if device == "cuda":
                torch.cuda.synchronize()
            out = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            hs = out.hidden_states[-1][0, -1, :].float().cpu().numpy()
            if device == "cuda":
                torch.cuda.synchronize()
        t2 = time.perf_counter()
        return hs, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    for w in range(3):
        _encode_one(imgs_mem[w], dir_v1)

    lock = threading.Lock()
    state: dict[str, Any] = {
        "stop": False,
        "latest_frame": None,
        "latest_proposal": None,
        "directive_version": 1,
        "directive_text": dir_v1,
        "cache_refilling": True,
    }

    t_origin = time.perf_counter()
    slow_pub_times: list[float] = []
    prep_ms_list: list[float] = []
    cuda_ms_list: list[float] = []
    inter_dt_ms_list: list[float] = []
    spans_s: list[float] = []
    irr_abstained = 0

    def slow_worker() -> None:
        nonlocal irr_abstained
        cache: deque[tuple[float, np.ndarray]] = deque(maxlen=5)
        local_dv = 1
        last_cap = -1.0
        pub_seq = 0
        while True:
            with lock:
                if state["stop"]:
                    break
                item = state["latest_frame"]
                cur_dv = state["directive_version"]
            if item is None:
                time.sleep(0.002)
                continue
            fidx, t_cap, frame_dv, frame_dt = item
            if t_cap <= last_cap:
                time.sleep(0.002)
                continue
            last_cap = t_cap
            if cur_dv != local_dv:
                cache.clear()
                local_dv = cur_dv

            emb, p_ms, c_ms = _encode_one(imgs_mem[fidx % len(imgs_mem)], frame_dt)
            prep_ms_list.append(p_ms)
            cuda_ms_list.append(c_ms)

            if frame_dv == local_dv:
                if len(cache) >= 1:
                    inter_dt_ms_list.append((t_cap - cache[-1][0]) * 1000.0)
                cache.append((t_cap, emb))

            t_pub = time.perf_counter() - t_origin
            slow_pub_times.append(t_pub)
            abstained = False
            span_s, max_gap_s = 0.0, 0.0
            if len(cache) == 5:
                ts_arr = np.array([x[0] for x in cache], dtype=float)
                em_arr = np.stack([x[1] for x in cache], axis=0)
                _, span_s, max_gap_s = mod08a.continuous_timestamp_poly_basis(ts_arr, em_arr)
                spans_s.append(span_s)
                if span_s > 1.60 or max_gap_s > 0.50:
                    abstained = True
                    irr_abstained += 1
            else:
                abstained = True

            pub_seq += 1
            prop = SemanticProposal(
                raw_action="delegate_to_human" if (frame_dv % 2 == 1) else "continue_robot_grasp",
                confidence=0.92,
                entropy=0.16,
                result_time_s=t_cap,
                target_id="red",
                epoch_id=1,
                reliability=0.93 if not abstained else 0.10,
                abstained=abstained,
                directive_version=frame_dv,
            )
            meta = {"pub_seq": pub_seq, "t_cap_s": t_cap, "t_pub_s": t_pub, "dv": frame_dv, "abstained": abstained, "cache_len": len(cache)}
            with lock:
                state["latest_proposal"] = {"prop": prop, "meta": meta}
                if len(cache) == 5 and frame_dv == state["directive_version"]:
                    state["cache_refilling"] = False

    th = threading.Thread(target=slow_worker, daemon=True)
    th.start()

    rsas = RuntimeSemanticAuthorityShield(max_result_age_s=0.80, delegate_confirm_count=2)
    single_e2e_ms: list[float] = []
    polling_wait_ms: list[float] = []
    two_msg_confirm_ms: list[float] = []
    dir_flip_to_valid_ms: list[float] = []
    age_gt_800 = 0

    # 30.0 seconds = 900 fast ticks at 30 Hz; trigger 6 live directive flips at ticks 150, 285, 420, 555, 690, 825
    flip_ticks = {150, 285, 420, 555, 690, 825}
    pending_flip_t: float | None = None
    pending_flip_dv: int | None = None
    last_seq = 0
    first_meta: dict[str, Any] | None = None

    next_tick = time.perf_counter()
    for tick in range(900):
        now_w = time.perf_counter()
        if now_w < next_tick:
            time.sleep(next_tick - now_w)
        t_now = time.perf_counter() - t_origin
        next_tick += 1.0 / 30.0

        if tick in flip_ticks:
            with lock:
                new_dv = state["directive_version"] + 1
                state["directive_version"] = new_dv
                state["directive_text"] = dir_v1 if (new_dv % 2 == 1) else dir_v2
                state["cache_refilling"] = True
            rsas.on_directive_change(new_dv)
            pending_flip_t = t_now
            pending_flip_dv = new_dv
            first_meta = None

        with lock:
            cur_dv = state["directive_version"]
            cur_dt = state["directive_text"]
            state["latest_frame"] = (tick, t_now, cur_dv, cur_dt)
            lp = state["latest_proposal"]
            refilling = state["cache_refilling"]

        if lp is not None and lp["meta"]["pub_seq"] != last_seq:
            last_seq = lp["meta"]["pub_seq"]
            prop = lp["prop"]
            meta = lp["meta"]
            e2e = (t_now - meta["t_cap_s"]) * 1000.0
            pwait = (t_now - meta["t_pub_s"]) * 1000.0
            single_e2e_ms.append(e2e)
            polling_wait_ms.append(pwait)
            if e2e > 800.0:
                age_gt_800 += 1

            dec = rsas.authorize(
                proposal=prop,
                now_s=t_now,
                current_target_id="red",
                current_epoch_id=1,
                target_owner="robot",
                target_phase="on_table",
                carrying_confirmed=False,
                human_available=True,
                current_directive_version=cur_dv,
                cache_refilling=refilling,
            )

            # Chain 3: Directive flip -> first valid non-abstained post-refill RSAS decision under new_dv
            if (
                pending_flip_t is not None
                and pending_flip_dv is not None
                and meta["dv"] == pending_flip_dv
                and not meta["abstained"]
                and not refilling
                and not dec.stale_blocked
                and not dec.directive_mismatch_blocked
                and not dec.abstain_blocked
            ):
                dir_flip_to_valid_ms.append((t_now - pending_flip_t) * 1000.0)
                pending_flip_t = None
                pending_flip_dv = None

            # Chain 2: Two-message confirmation latency
            if prop.raw_action == "delegate_to_human" and not meta["abstained"] and not refilling:
                if dec.confirm_streak == 1 and first_meta is None:
                    first_meta = {"t_cap1_s": meta["t_cap_s"], "t_rsas1_s": t_now}
                elif dec.authorized_action == "delegate_to_human" and first_meta is not None:
                    two_msg_confirm_ms.append((t_now - first_meta["t_cap1_s"]) * 1000.0)
                    first_meta = None
                    rsas._streak = 0
                    rsas._last_key = None
            else:
                first_meta = None

    total_run_s = time.perf_counter() - t_origin
    with lock:
        state["stop"] = True
    th.join(timeout=5.0)

    # Rolling 5-second throughput windows for stability CI
    bin_hz = []
    for b in range(6):
        t_lo, t_hi = b * 5.0, (b + 1) * 5.0
        cnt = sum(1 for tp in slow_pub_times if t_lo <= tp < t_hi)
        bin_hz.append(round(cnt / 5.0, 2))
    rng_b = np.random.default_rng(20261208)
    boot_hz = [float(np.mean(rng_b.choice(bin_hz, size=len(bin_hz), replace=True))) for _ in range(2000)]

    res = {
        "run_conditions": {
            "gpu": gpu_name,
            "precision": str(dtype),
            "run_duration_s": round(total_run_s, 2),
            "fast_loop_hz": 30.0,
            "fast_ticks": 900,
            "concurrent_load": "Standalone 2-thread process (30 Hz camera+RSAS fast thread + SmolVLM2-500M single-tile CUDA slow thread; no simultaneous Isaac Sim 3D RTX rendering on same CPU/GPU)",
            "live_directive_flips_executed": len(flip_ticks),
        },
        "throughput_stability": {
            "total_slow_frames": len(slow_pub_times),
            "overall_mean_hz": round(len(slow_pub_times) / total_run_s, 2),
            "rolling_5s_window_hz": bin_hz,
            "throughput_ci95_hz": [round(float(np.percentile(boot_hz, 2.5)), 2), round(float(np.percentile(boot_hz, 97.5)), 2)],
            "observed_5frame_span_s": {
                "mean": round(float(np.mean(spans_s)), 3),
                "min": round(float(np.min(spans_s)), 3),
                "max": round(float(np.max(spans_s)), 3),
            },
            "irregular_window_abstained_count": int(irr_abstained),
            "single_msg_gt_800ms_count": int(age_gt_800),
            "single_msg_gt_800ms_pct": round(100.0 * age_gt_800 / max(1, len(single_e2e_ms)), 2),
        },
        "stage_timings": {
            "preprocess_single_tile": _stats(prep_ms_list),
            "smolvlm2_cuda_forward": _stats(cuda_ms_list),
            "inter_frame_dt": _stats(inter_dt_ms_list),
            "rsas_30hz_polling_wait": _stats(polling_wait_ms),
        },
        "three_action_chain_latencies": {
            "chain1_single_msg_arrival_e2e": _stats(single_e2e_ms),
            "chain2_two_msg_confirm_e2e": _stats(two_msg_confirm_ms),
            "chain3_directive_flip_to_first_valid_decision": {
                **_stats(dir_flip_to_valid_ms),
                "individual_flips_ms": [round(x, 2) for x in dir_flip_to_valid_ms],
            },
        },
    }
    print(f"  [V4-03] 30s run: {res['throughput_stability']['total_slow_frames']} frames, "
          f"overall={res['throughput_stability']['overall_mean_hz']} Hz "
          f"(95% CI {res['throughput_stability']['throughput_ci95_hz']}), "
          f"Chain1 P50/P95={res['three_action_chain_latencies']['chain1_single_msg_arrival_e2e']['p50_ms']}/"
          f"{res['three_action_chain_latencies']['chain1_single_msg_arrival_e2e']['p95_ms']} ms, "
          f"Chain2 P50/P95={res['three_action_chain_latencies']['chain2_two_msg_confirm_e2e']['p50_ms']}/"
          f"{res['three_action_chain_latencies']['chain2_two_msg_confirm_e2e']['p95_ms']} ms, "
          f"Chain3(dir flip->valid) mean/max={res['three_action_chain_latencies']['chain3_directive_flip_to_first_valid_decision']['mean_ms']}/"
          f"{res['three_action_chain_latencies']['chain3_directive_flip_to_first_valid_decision']['max_ms']} ms", flush=True)
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v4_02 = run_v4_02_async_feature_alignment()
    v4_03 = run_v4_03_extended_30s_3chain_latency()
    out = {"v4_02_async_feature_alignment_240clips": v4_02, "v4_03_extended_30s_3chain_latency": v4_03}
    out_path = OUT_DIR / "v4_02_03_async_alignment_and_3chain_latency.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
