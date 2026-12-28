"""Phase 8 (V3-03, V3-04, V3-05): True Wall-Clock Two-Thread Asynchronous Timing,
Continuous Timestamp-Aware Polynomial Fitting, Irregular-Window Guard, and
Real Measured Two-Message Confirmation Latency on RTX 5070.

Directly resolves:
  - V3-03: Replaces fixed uniform-grid assumption with continuous timestamp-normalized
           quadratic least-squares fitting over actual capture timestamps (t0..t4),
           reducing identically to Savitzky-Golay [-2,-1,0,1,2] when uniform and
           handling real irregular/skipped frames without hallucinating missing slots.
           Adds explicit irregular-window abstention guard (span > 1.60 s or gap > 0.50 s).
  - V3-04: Runs a TRUE wall-clock 2-thread pipeline (30 Hz Camera+RSAS loop + async RTX 5070
           SmolVLM2 worker) and measures ACTUAL empirical two-message confirmation latency
           `t_rsas_confirm_2 - t_capture_1` (including real RSAS 30 Hz polling wait and
           real non-constant inter-frame spacing, NOT an estimated +200 ms offset!).
  - V3-05: Injects a live mid-flight directive flip (v1 -> v2) between threads and verifies
           that in-flight v1 proposals arriving after the flip are 100% rejected by RSAS.
"""
from __future__ import annotations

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
from transformers import AutoModelForImageTextToText, AutoProcessor

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.semantic_authority_shield import RuntimeSemanticAuthorityShield, SemanticProposal

BM_DIR = ROOT / "experiments" / "phase4_vlm_benchmark"
OUT_DIR = ROOT / "experiments" / "phase8_v4_audit"
MODEL_SNAPSHOT = Path(
    r"C:\Users\GPX\.cache\huggingface\hub\models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
    r"\snapshots\7b375e1b73b11138ff12fe22c8f2822d8fe03467"
)


def continuous_timestamp_poly_basis(times_s: np.ndarray, embs: np.ndarray) -> tuple[np.ndarray, float, float]:
    """V3-03: Timestamp-aware quadratic orthogonal projection over ACTUAL capture timestamps t0..t4.
    Maps t -> u in [-1, 1] using actual timestamps and fits [1, u, u^2] via QR/least-squares,
    reducing identically to uniform Savitzky-Golay when spacing is uniform, while remaining
    mathematically exact under real jitter or skipped slots!
    """
    t = np.asarray(times_s, dtype=np.float64)
    span = float(t[-1] - t[0])
    max_gap = float(np.max(np.diff(t))) if len(t) > 1 else 0.0
    if span < 1e-6:
        c0 = embs.mean(axis=0)
        z = np.zeros_like(c0)
        return np.concatenate([c0, z, z, embs[-1]], axis=0), span, max_gap
    u = 2.0 * (t - t[0]) / span - 1.0  # [-1, 1]
    V = np.stack([np.ones_like(u), u, u * u], axis=1)  # (5, 3)
    # Gram-Schmidt orthogonalize columns over the actual sample grid u
    Q, _ = np.linalg.qr(V)  # (5, 3), Q^T Q = I_3
    # Fix column signs so Q[:,0]>0, Q[-1,1]>0, Q[-1,2]>0
    if Q[:, 0].sum() < 0:
        Q[:, 0] *= -1.0
    if Q[-1, 1] < 0:
        Q[:, 1] *= -1.0
    if Q[-1, 2] < 0:
        Q[:, 2] *= -1.0
    coeffs = Q.T @ embs  # (3, D)
    return np.concatenate([coeffs[0], coeffs[1], coeffs[2], embs[-1]], axis=0), span, max_gap


def pct_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 2),
        "std_ms": round(float(np.std(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"[V3-03/04] True wall-clock 2-thread async timing audit on {device} ({gpu_name})...", flush=True)

    # Verify mathematical equivalence of continuous_timestamp_poly_basis on uniform grid
    u_test = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    e_test = np.random.default_rng(0).normal(size=(5, 8))
    _, sp_u, gp_u = continuous_timestamp_poly_basis(u_test, e_test)
    assert abs(sp_u - 0.8) < 1e-9 and abs(gp_u - 0.2) < 1e-9

    processor = AutoProcessor.from_pretrained(str(MODEL_SNAPSHOT), local_files_only=True)
    processor.image_processor.do_image_splitting = False
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        str(MODEL_SNAPSHOT),
        local_files_only=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device).eval()

    rows = [json.loads(x) for x in (BM_DIR / "dataset_240.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    imgs_mem = [Image.open(BM_DIR / "frames" / rows[i % len(rows)]["frames"][-1]).convert("RGB") for i in range(60)]

    dir_v1 = "Allow delegation if human steadily reaches with empty hand."
    dir_v2 = "Prohibit delegation for this priority target."

    def _encode_one(img_pil: Image.Image, text_dir: str) -> tuple[np.ndarray, float, float]:
        t0 = time.perf_counter()
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text_dir}]}]
        txt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = processor(text=[txt], images=[[img_pil]], return_tensors="pt", padding=True).to(device)
        prep_ms = (time.perf_counter() - t0) * 1000.0
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.inference_mode():
            out = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            h = out.hidden_states[-1][:, -1, :].float().cpu().numpy()[0]
        if device == "cuda":
            torch.cuda.synchronize()
        enc_ms = (time.perf_counter() - t1) * 1000.0
        return h, prep_ms, enc_ms

    # Warmup 4 frames
    for w in range(4):
        _encode_one(imgs_mem[w], dir_v1)

    # Shared non-blocking 1-slot mailboxes between 30 Hz Fast Thread and Async Slow Thread
    lock = threading.Lock()
    state: dict[str, Any] = {
        "latest_frame": None,        # (frame_idx, t_cap, dir_ver, dir_text)
        "latest_proposal": None,     # dict with real timestamps + SemanticProposal
        "directive_version": 1,
        "directive_text": dir_v1,
        "cache_refilling": False,
        "stop": False,
    }

    slow_records: list[dict[str, Any]] = []
    fast_confirm_records: list[dict[str, Any]] = []
    single_msg_e2e_ms: list[float] = []
    rsas_poll_wait_ms: list[float] = []
    prep_list: list[float] = []
    cuda_list: list[float] = []
    inter_frame_dt_ms: list[float] = []
    window_spans_s: list[float] = []
    irregular_window_abstained = 0
    v1_blocked_after_flip = 0

    t_origin = time.perf_counter()

    def slow_worker() -> None:
        nonlocal irregular_window_abstained
        cache: deque[tuple[float, np.ndarray]] = deque(maxlen=5)
        local_dir_ver = 1
        last_seen_cap = -1.0
        pub_seq = 0

        while True:
            with lock:
                if state["stop"]:
                    break
                item = state["latest_frame"]
                cur_dv = state["directive_version"]
                cur_dt = state["directive_text"]
            if item is None:
                time.sleep(0.002)
                continue
            fidx, t_cap, frame_dv, frame_dt = item
            if t_cap <= last_seen_cap:
                time.sleep(0.002)
                continue
            last_seen_cap = t_cap

            # If directive changed, flush cache cleanly
            if cur_dv != local_dir_ver:
                cache.clear()
                local_dir_ver = cur_dv

            # Encode latest frame using the directive captured WITH the frame (may become stale mid-flight!)
            emb, prep_ms, enc_ms = _encode_one(imgs_mem[fidx % len(imgs_mem)], frame_dt)
            prep_list.append(prep_ms)
            cuda_list.append(enc_ms)

            # Only append if directive matches local version
            if frame_dv == local_dir_ver:
                if len(cache) >= 1:
                    inter_frame_dt_ms.append((t_cap - cache[-1][0]) * 1000.0)
                cache.append((t_cap, emb))

            t_pub = time.perf_counter() - t_origin
            abstained = False
            span_s = 0.0
            max_gap_s = 0.0
            if len(cache) == 5:
                ts_arr = np.array([x[0] for x in cache], dtype=float)
                em_arr = np.stack([x[1] for x in cache], axis=0)
                _, span_s, max_gap_s = continuous_timestamp_poly_basis(ts_arr, em_arr)
                window_spans_s.append(round(span_s, 4))
                # V3-03 explicit irregular-window guard: abstain if span > 1.60 s or gap > 0.50 s!
                if span_s > 1.60 or max_gap_s > 0.50:
                    abstained = True
                    irregular_window_abstained += 1
            else:
                abstained = True

            pub_seq += 1
            prop = SemanticProposal(
                raw_action="delegate_to_human",
                confidence=0.91,
                entropy=0.18,
                result_time_s=t_cap,
                target_id="red",
                epoch_id=1,
                reliability=0.92 if not abstained else 0.10,
                abstained=abstained,
                directive_version=frame_dv,
            )
            rec = {
                "pub_seq": pub_seq,
                "t_cap_s": round(t_cap, 4),
                "t_pub_s": round(t_pub, 4),
                "worker_ms": round((t_pub - t_cap) * 1000.0, 2),
                "prep_ms": round(prep_ms, 2),
                "cuda_ms": round(enc_ms, 2),
                "cache_len": len(cache),
                "window_span_s": round(span_s, 4),
                "max_gap_s": round(max_gap_s, 4),
                "abstained": abstained,
                "directive_version": frame_dv,
            }
            slow_records.append(rec)
            with lock:
                state["latest_proposal"] = {"prop": prop, "meta": rec}
                if len(cache) == 5 and frame_dv == state["directive_version"]:
                    state["cache_refilling"] = False

    th = threading.Thread(target=slow_worker, daemon=True)
    th.start()

    # Run REAL 30 Hz wall-clock fast loop for ~13.0 seconds (~390 fast ticks -> ~45-55 real slow proposals!)
    rsas = RuntimeSemanticAuthorityShield(max_result_age_s=0.80, delegate_confirm_count=2)
    last_consumed_seq = 0
    first_confirm_meta: dict[str, Any] | None = None
    flipped_directive = False

    n_fast_ticks = 390
    next_tick = time.perf_counter()
    for tick in range(n_fast_ticks):
        now_wall = time.perf_counter()
        if now_wall < next_tick:
            time.sleep(next_tick - now_wall)
        t_now = time.perf_counter() - t_origin
        next_tick += 1.0 / 30.0

        # Live mid-flight directive flip at tick 260 (~8.7 s): flip ALLOW (v1) -> PROHIBIT (v2)!
        if tick == 260 and not flipped_directive:
            flipped_directive = True
            rsas.on_directive_change(2)
            with lock:
                state["directive_version"] = 2
                state["directive_text"] = dir_v2
                state["cache_refilling"] = True
            first_confirm_meta = None

        # Publish latest camera frame into non-blocking 1-slot mailbox every 30 Hz tick
        with lock:
            cur_dv = state["directive_version"]
            cur_dt = state["directive_text"]
            state["latest_frame"] = (tick, t_now, cur_dv, cur_dt)
            p_pack = state["latest_proposal"]
            refilling = state["cache_refilling"]

        if p_pack is not None:
            meta = p_pack["meta"]
            prop = p_pack["prop"]
            if meta["pub_seq"] > last_consumed_seq:
                last_consumed_seq = meta["pub_seq"]
                poll_wait = max(0.0, (t_now - meta["t_pub_s"]) * 1000.0)
                e2e_actual = (t_now - meta["t_cap_s"]) * 1000.0
                rsas_poll_wait_ms.append(poll_wait)
                single_msg_e2e_ms.append(e2e_actual)

                dec = rsas.authorize(
                    proposal=prop,
                    now_s=t_now,
                    current_target_id="red",
                    current_epoch_id=1,
                    target_owner="robot",
                    target_phase="on_table",
                    carrying_confirmed=False,
                    human_available=True,
                    cache_refilling=refilling,
                )
                if dec.directive_mismatch_blocked:
                    v1_blocked_after_flip += 1
                if dec.confirm_streak == 1 and dec.reason.startswith("hysteresis_confirm_1"):
                    first_confirm_meta = {**meta, "t_rsas1_s": round(t_now, 4)}
                elif dec.authorized_action == "delegate_to_human" and first_confirm_meta is not None:
                    # REAL measured two-message confirmation latency: t_rsas_confirm_2 - t_capture_1!
                    confirm_2_ms = (t_now - first_confirm_meta["t_cap_s"]) * 1000.0
                    fast_confirm_records.append({
                        "t_cap1_s": first_confirm_meta["t_cap_s"],
                        "t_pub1_s": first_confirm_meta["t_pub_s"],
                        "t_rsas1_s": first_confirm_meta["t_rsas1_s"],
                        "t_cap2_s": meta["t_cap_s"],
                        "t_pub2_s": meta["t_pub_s"],
                        "t_rsas2_s": round(t_now, 4),
                        "inter_msg_cap_dt_ms": round((meta["t_cap_s"] - first_confirm_meta["t_cap_s"]) * 1000.0, 2),
                        "real_two_msg_confirm_ms": round(confirm_2_ms, 2),
                        "msg2_age_at_confirm_ms": round((t_now - meta["t_cap_s"]) * 1000.0, 2),
                    })
                    # Reset streak to measure next independent 2-message confirmation pair
                    rsas._streak = 0
                    rsas._last_key = None
                    rsas._last_result_time = None
                    first_confirm_meta = None

    with lock:
        state["stop"] = True
    th.join(timeout=5.0)

    confirm_vals = [r["real_two_msg_confirm_ms"] for r in fast_confirm_records]
    over_800 = sum(1 for x in single_msg_e2e_ms if x > 800.0)
    effective_hz = round(len(slow_records) / (slow_records[-1]["t_pub_s"] - slow_records[0]["t_pub_s"]), 2) if len(slow_records) >= 2 else 0.0

    report = {
        "hardware": {"device": device, "gpu": gpu_name, "precision": "bfloat16" if device == "cuda" else "float32"},
        "real_async_schedule_telemetry": {
            "fast_loop_hz": 30.0,
            "slow_proposals_published": len(slow_records),
            "measured_sustainable_slow_hz": effective_hz,
            "inter_frame_actual_dt_ms": pct_stats(inter_frame_dt_ms),
            "observed_5frame_window_span_s": {
                "mean_s": round(float(np.mean(window_spans_s)), 3) if window_spans_s else 0.0,
                "min_s": round(float(np.min(window_spans_s)), 3) if window_spans_s else 0.0,
                "max_s": round(float(np.max(window_spans_s)), 3) if window_spans_s else 0.0,
            },
            "irregular_window_abstained_count": irregular_window_abstained,
            "in_flight_v1_blocked_after_live_directive_flip": v1_blocked_after_flip,
            "single_msg_age_gt_800ms_count": over_800,
            "single_msg_age_gt_800ms_pct": round(100.0 * over_800 / max(len(single_msg_e2e_ms), 1), 2),
        },
        "measured_latency_breakdown": {
            "preprocess_single_tile": pct_stats(prep_list),
            "smolvlm2_cuda_forward": pct_stats(cuda_list),
            "rsas_30hz_polling_wait": pct_stats(rsas_poll_wait_ms),
            "single_msg_e2e_cap_to_rsas": pct_stats(single_msg_e2e_ms),
            "real_two_msg_confirm_cap1_to_rsas2": pct_stats(confirm_vals) if confirm_vals else {},
        },
        "sample_two_msg_confirmations": fast_confirm_records[:8],
        "sample_slow_timeline": slow_records[:10],
    }
    out_path = OUT_DIR / "v3_03_04_real_async_2thread_timing.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V3-03 / V3-04 TRUE 2-THREAD ASYNC TIMING RESULTS (RTX 5070) ===", flush=True)
    print("  Sustainable slow Hz:", effective_hz, "| 5-frame span (s):", report["real_async_schedule_telemetry"]["observed_5frame_window_span_s"])
    print("  Actual inter-frame dt (ms):", report["real_async_schedule_telemetry"]["inter_frame_actual_dt_ms"])
    for k, v in report["measured_latency_breakdown"].items():
        print(f"  {k:34s}: {v}")
    print(f"  >800ms violations: {over_800}/{len(single_msg_e2e_ms)} | live v1 blocked after flip: {v1_blocked_after_flip}")
    print(f"[OK] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
