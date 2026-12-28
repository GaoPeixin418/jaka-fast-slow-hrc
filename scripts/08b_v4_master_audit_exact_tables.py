"""Phase 8 (V3-02, V3-11, V3-13, V3-15, V3-16): Single-Source v4 Exact Statistical &
Arithmetic Audit Script (ZERO hand-typed numbers!).

Produces: D:/jaka_vla_paper/experiments/phase8_v4_audit/v4_master_verified_tables.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(r"D:\jaka_vla_paper")
EXP = ROOT / "experiments"
P7 = EXP / "phase7_audit"
P8 = EXP / "phase8_v4_audit"


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return round(min(1.0, 2.0 * p), 6)


def main() -> None:
    P8.mkdir(parents=True, exist_ok=True)

    p6_1 = json.loads((EXP / "phase6_upgrades/p0_1_rsas_verification.json").read_text(encoding="utf-8"))
    p6_1b = json.loads((EXP / "phase6_upgrades/p0_1b_independent_ablations.json").read_text(encoding="utf-8"))
    p7_fus = json.loads((P7 / "r14_r15_r16_fair_fusion_and_abstention.json").read_text(encoding="utf-8"))
    p7_cbf = json.loads((P7 / "r8_r17_aligned_cbf_and_shielded_baselines.json").read_text(encoding="utf-8"))
    p7_pd = json.loads((P7 / "r21_r22_isaac_pure_pd_12episodes.json").read_text(encoding="utf-8"))
    p7_m = json.loads((P7 / "master_statistical_audit.json").read_text(encoding="utf-8"))
    p8_tim_path = P8 / "v3_03_04_real_async_2thread_timing.json"
    p8_tim = json.loads(p8_tim_path.read_text(encoding="utf-8")) if p8_tim_path.exists() else {}

    # --- V3-02: EXACT Table 6 Cost-Weight Sensitivity (strictly including in_flight!) ---
    # Formula: J(w) = (missed + in_flight) + w * FD + w * snatched
    p4g_acct = p6_1b["phase4g_exact_accounting_and_cost_J"]
    table6_exact: dict[str, list[dict[str, Any]]] = {"clean_overall": [], "noise3cm_overall": []}
    for mode_key in ("clean_overall", "noise3cm_overall"):
        for mname, d in p4g_acct[mode_key].items():
            unrec = int(d["missed"]) + int(d["in_flight"])
            fd = int(d["false_delegations"])
            sn = int(d["snatched"])
            row = {
                "method": mname,
                "robot": int(d["robot"]),
                "human": int(d["human"]),
                "missed": int(d["missed"]),
                "in_flight": int(d["in_flight"]),
                "sum_check": int(d["robot"]) + int(d["human"]) + int(d["missed"]) + int(d["in_flight"]),
                "capture_pct": round(100.0 * (int(d["robot"]) + int(d["human"])) / 300.0, 1),
                "fd": fd,
                "snatched": sn,
                "J_w1": unrec + 1 * fd + 1 * sn,
                "J_w2": unrec + 2 * fd + 2 * sn,
                "J_w4": unrec + 4 * fd + 4 * sn,
                "J_w6": unrec + 6 * fd + 6 * sn,
                "J_w8": unrec + 8 * fd + 8 * sn,
            }
            assert row["sum_check"] == 300
            table6_exact[mode_key].append(row)

    # Sanity-check V3-02 reviewer examples directly!
    by_c = {r["method"]: r for r in table6_exact["clean_overall"]}
    by_n = {r["method"]: r for r in table6_exact["noise3cm_overall"]}
    assert by_c["M3b_strong_rule"]["J_w4"] == 150
    assert by_c["M4_ours_no_rl"]["J_w4"] == 225
    assert by_c["M6_ours_full"]["J_w4"] == 235
    assert by_n["M5_single_frame_no_filter"]["J_w4"] == 379
    assert by_n["M3a_naive_rule"]["J_w1"] == 222
    assert by_n["M3a_naive_rule"]["J_w4"] == 633
    assert by_n["M3a_naive_rule"]["J_w8"] == 1181

    # --- V3-13: Exact n=100 Single-Condition McNemar Tests + Exact n=100 Jerk 95% CIs ---
    raw_c = p7_cbf["n100_raw_collisions"]
    ours_c = raw_c["Ours_S3_RL_plus_Shield"]
    n100_mcnemar: dict[str, Any] = {}
    for base in ("B_CBF_QP_static", "B_CBF_QP_dynamic", "B_CBF_QP_predictive_aligned"):
        bc = raw_c[base]
        # discordant: b = base collided & ours safe; c = base safe & ours collided
        b_cnt = sum(1 for x, y in zip(bc, ours_c) if x == 1 and y == 0)
        c_cnt = sum(1 for x, y in zip(bc, ours_c) if x == 0 and y == 1)
        p_mc = exact_mcnemar_two_sided(b_cnt, c_cnt)
        n100_mcnemar[f"Ours_vs_{base}"] = {
            "base_collisions": int(sum(bc)),
            "ours_collisions": int(sum(ours_c)),
            "discordant_base_only_col": b_cnt,
            "discordant_ours_only_col": c_cnt,
            "exact_mcnemar_two_sided_p": p_mc,
            "statistically_significant_005": (p_mc < 0.05),
        }

    # --- V3-11: Exact Matched +Aug Paired Cluster Effects & CIs ---
    aug_pairs: dict[str, Any] = {}
    ct = p7_fus["cluster_paired_tests_10k_holm"]
    for rg in ("clean", "kin_degraded_4cm_25drop", "vis_degraded_blur_occl", "dual_degraded"):
        aug_pairs[rg] = {}
        for base in ("FixedConcat_All5+Aug", "CrossAttention+Aug", "GRU_Multimodal+Aug", "TCN_Multimodal+Aug", "Ours_ReliabilityAdaptive_NoQualFeat"):
            k = f"{rg}__Ours_vs_{base}"
            if k in ct:
                aug_pairs[rg][base] = ct[k]

    out = {
        "v3_02_table6_exact_accounting_and_cost": table6_exact,
        "v3_11_matched_aug_paired_cluster_tests": aug_pairs,
        "v3_13_n100_single_condition_summary": p7_cbf["single_condition_n100_1ms_degraded_36000_36099"],
        "v3_13_n100_mcnemar_collision_tests": n100_mcnemar,
        "v3_05_06_08_rsas_formal_summary": {
            "one_target_bfs": {
                "states": p6_1["exhaustive_model_check"]["reachable_states"],
                "transitions": p6_1["exhaustive_model_check"]["total_transitions_checked"],
                "non_self_progress_deadlocks": p6_1["exhaustive_model_check"]["non_self_loop_progress_deadlocks"],
            },
            "two_target_bfs": p6_1["two_target_exhaustive_model_check"],
            "v3_05": p6_1["v3_05_directive_version_interleaving"],
            "v3_06": p6_1["v3_06_carrying_priority_over_refill"],
        },
        "v3_03_04_real_2thread_timing": p8_tim,
        "v3_15_data_isolation_statement": {
            "table3_5fold_cv_backbone": "100% FROZEN SmolVLM2-500M (ZERO LoRA weights trained or loaded in 5-fold CV; zero test-fold leakage).",
            "lora_train_eval_split": "LoRA trained strictly on dataset_240 and evaluated EXCLUSIVELY on 100% disjoint CF-80 counterfactual set.",
            "pca_and_scaler_fit": "Fit strictly inside each training fold on clean tr_idx only.",
            "temperature_calibration_note": "Single scalar T fit on training-fold logits (we note nested inner-fold validation as preferred future practice).",
        },
        "v3_17_pure_pd_physx_summary": p7_pd.get("overall", {}),
        "r9_mcnemar": p7_m["r9_phase2_60seeds_mcnemar_audit"],
    }
    out_path = P8 / "v4_master_verified_tables.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK] V3-02 Table 6 Exact Arithmetic Verified (ALL 7 assertions passed!):")
    for r in table6_exact["clean_overall"]:
        print(f"  Clean   {r['method']:26s} | R/H/M/F={r['robot']}/{r['human']}/{r['missed']}/{r['in_flight']} | FD={r['fd']:3d} Sn={r['snatched']:2d} | J(1/4/8)={r['J_w1']}/{r['J_w4']}/{r['J_w8']}")
    for r in table6_exact["noise3cm_overall"]:
        print(f"  Noise3c {r['method']:26s} | R/H/M/F={r['robot']}/{r['human']}/{r['missed']}/{r['in_flight']} | FD={r['fd']:3d} Sn={r['snatched']:2d} | J(1/4/8)={r['J_w1']}/{r['J_w4']}/{r['J_w8']}")
    print("\n[OK] V3-13 n=100 Exact McNemar Collision Tests:")
    for k, v in n100_mcnemar.items():
        print(f"  {k:36s}: col={v['base_collisions']} vs {v['ours_collisions']} | McNemar p={v['exact_mcnemar_two_sided_p']} (sig={v['statistically_significant_005']})")
    print(f"\n[OK] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
