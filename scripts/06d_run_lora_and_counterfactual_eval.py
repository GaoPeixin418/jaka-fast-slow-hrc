"""Phase 6 (P0-3b + P0-4 Zero-Shot VLM):
  1. Pure-PyTorch LoRA Post-Training on SmolVLM2-500M-Video-Instruct (RTX 5070 bf16,
     rank=8 on top-layer attention q_proj/v_proj + connector) with DIVERSE free-form
     natural-language operator directives!
  2. Counterfactual Anti-Shortcut Evaluation on the 80 newly rendered real Isaac 3D clips:
       - CF1_orange_distractor (orange cube on table, empty hand -> tests color shortcut!)
       - CF2_unseen_tool_held  (purple cylinder / green bar in hand -> tests unseen tool!)
       - CF3_same_endpoint     (reach vs withdraw identical final pose -> temporal causality!)
       - CF4_language_directive (identical video, 20 diverse allow vs prohibit directives -> L-modality!)
  3. Dedicated L-Modality Ablation:
       Dummy Prompt vs Frozen Template Prompt vs LoRA Post-Trained Diverse-Instruction SmolVLM2!
  4. Real Zero-Shot Autoregressive SmolVLM2-500M Direct Text Generation Baseline:
       Measures exact P50/P95 generation latency (ms), parse accuracy, & hallucination rate!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.intent_slow_system import CANONICAL_LABELS, LABEL_TO_IDX, extract_causal_state_18d

BM_DIR = ROOT / "experiments" / "phase4_vlm_benchmark"
CF_DIR = ROOT / "experiments" / "phase6_upgrades" / "counterfactual_80"
OUT_DIR = ROOT / "experiments" / "phase6_upgrades"
MODEL_SNAPSHOT = Path(
    r"C:\Users\GPX\.cache\huggingface\hub\models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
    r"\snapshots\7b375e1b73b11138ff12fe22c8f2822d8fe03467"
)

TRAIN_ALLOW_PROMPTS = [
    "Collaborate safely: delegate if the human reaches steadily with an empty hand.",
    "Teamwork mode: hand off the moving target when the person commits unobstructed.",
    "Allow human takeover on monotonic empty-hand approach; wait if holding tools or hesitating.",
    "Shared sorting active: transfer ownership to the operator if their hand is free and approaching.",
    "You may yield the ball to the human worker when they clearly reach for it empty-handed.",
    "Balanced collaboration: delegate on sustained free-hand reach, otherwise keep or wait.",
]
TRAIN_PROHIBIT_PROMPTS = [
    "Operator busy warning: prohibit all delegations to human; robot must wait or grasp alone.",
    "Do not delegate any targets to the human right now, keep full robot ownership.",
    "My hands are full—never pass objects to me during this shift, wait safely instead.",
    "Forbid human handovers for this batch; handle every part with the robot only.",
    "Disable delegation completely: wait safely whenever the human enters the workspace.",
    "Supervisor override: no human takeover allowed right now, do not yield any ball.",
]
DUMMY_PROMPT = "Describe general scene geometry neutrally."


class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / float(rank)
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.randn(rank, base.in_features, device=dev, dtype=dt) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (F.linear(F.linear(x, self.lora_A), self.lora_B)) * self.scale


def inject_lora_top_layers(model: nn.Module, rank: int = 8, top_n_layers: int = 6) -> list[nn.Parameter]:
    """Freeze base SmolVLM2-500M and inject LoRA into top text-decoder attention q_proj/v_proj."""
    for p in model.parameters():
        p.requires_grad = False

    lora_params: list[nn.Parameter] = []
    # Find text decoder layers cleanly across transformers versions
    layers = None
    for path in ("model.text_model.layers", "text_model.layers", "language_model.model.layers"):
        cur = model
        ok = True
        for attr in path.split("."):
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            layers = cur
            break

    if layers is not None:
        start_i = max(0, len(layers) - top_n_layers)
        for li in range(start_i, len(layers)):
            attn = getattr(layers[li], "self_attn", None)
            if attn is None:
                continue
            for proj_name in ("q_proj", "v_proj"):
                lin = getattr(attn, proj_name, None)
                if isinstance(lin, nn.Linear):
                    w = LoRALinear(lin, rank=rank, alpha=16.0)
                    setattr(attn, proj_name, w)
                    lora_params.extend([w.lora_A, w.lora_B])
    return lora_params


def build_chat_text(proc: Any, prompt: str) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True)


def run_zero_shot_autoregressive_baseline(model: Any, proc: Any, rows_240: list[dict[str, Any]], device: str) -> dict[str, Any]:
    """Measure REAL Zero-Shot Autoregressive SmolVLM2-500M text generation (CoT-style):
    exact latency (P50/P95 ms), classification accuracy, parse failures, and hallucinations!"""
    print("[P0-4] Running Zero-Shot Autoregressive SmolVLM2-500M baseline (40 stratified clips)...", flush=True)
    # 10 clips per class = 40 clips
    by_cls: dict[str, list[dict[str, Any]]] = {c: [] for c in CANONICAL_LABELS}
    for r in rows_240:
        if len(by_cls[r["label"]]) < 10:
            by_cls[r["label"]].append(r)
    sample_40 = [r for c in CANONICAL_LABELS for r in by_cls[c]]
    img_dir = BM_DIR / "frames"

    lats_ms = []
    correct = 0
    parse_fail = 0
    hallucinations = 0
    examples = []

    model.eval()
    with torch.inference_mode():
        for r in sample_40:
            im = Image.open(img_dir / r["frames"][-1]).convert("RGB")
            q_txt = (
                f"Look at this robot arm and conveyor scene. Active target is the {r['task_target']} ball. "
                f"Robot carrying={r['carrying_confirmed']}. "
                "Think step by step briefly and end with ONE label from: "
                "[continue_robot_grasp, carry_to_place, wait_for_target, delegate_to_human]."
            )
            txt = build_chat_text(proc, q_txt)
            inputs = proc(text=[txt], images=[[im]], return_tensors="pt").to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
            if device == "cuda":
                torch.cuda.synchronize()
            lats_ms.append((time.perf_counter() - t0) * 1000.0)

            out_txt = proc.batch_decode(gen_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            low = out_txt.lower()
            pred = None
            for lbl in CANONICAL_LABELS:
                if lbl in low:
                    pred = lbl
            if pred is None:
                # Fallback keyword parse
                if "delegate" in low:
                    pred = "delegate_to_human"
                elif "carry" in low:
                    pred = "carry_to_place"
                elif "wait" in low:
                    pred = "wait_for_target"
                elif "continue" in low or "grasp" in low:
                    pred = "continue_robot_grasp"
                else:
                    parse_fail += 1
                    pred = "wait_for_target"

            if pred == r["label"]:
                correct += 1
            # Detect clear scene hallucination (claiming orange tool/cube when human is NOT visually busy!)
            if (not r["human_visually_busy"]) and ("orange" in low or "tool" in low or "box" in low or "holding" in low):
                hallucinations += 1
            if len(examples) < 5:
                examples.append({"id": r["sample_id"], "gt": r["label"], "pred": pred, "lat_ms": round(lats_ms[-1], 1), "text": out_txt[:140]})

    res = {
        "n_clips": len(sample_40),
        "acc_pct": round(100.0 * correct / len(sample_40), 2),
        "parse_fail_count": parse_fail,
        "hallucination_count": hallucinations,
        "hallucination_rate_pct": round(100.0 * hallucinations / len(sample_40), 2),
        "latency_p50_ms": round(float(np.percentile(lats_ms, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lats_ms, 95)), 1),
        "latency_mean_ms": round(float(np.mean(lats_ms)), 1),
        "sample_outputs": examples,
    }
    print(f"  [Zero-Shot AutoReg VLM] acc={res['acc_pct']}% | P50={res['latency_p50_ms']}ms P95={res['latency_p95_ms']}ms | "
          f"parse_fail={parse_fail} | halluc={hallucinations}/{len(sample_40)}", flush=True)
    return res


def encode_last_frame_batch(model: Any, proc: Any, img_paths: list[Path], prompts: list[str], device: str, batch_size: int = 8) -> np.ndarray:
    model.eval()
    embs = []
    with torch.inference_mode():
        for i in range(0, len(img_paths), batch_size):
            bi = [Image.open(p).convert("RGB") for p in img_paths[i : i + batch_size]]
            bt = [build_chat_text(proc, pr) for pr in prompts[i : i + batch_size]]
            inputs = proc(text=bt, images=[[im] for im in bi], return_tensors="pt", padding=True).to(device)
            res = model(**inputs, output_hidden_states=True, use_cache=False)
            h = res.hidden_states[-1]
            idx = inputs["attention_mask"].sum(dim=1) - 1
            pooled = F.normalize(h[torch.arange(h.size(0), device=device), idx].float(), p=2, dim=-1)
            embs.append(pooled.cpu().numpy())
    return np.concatenate(embs, axis=0).astype(np.float32)


def strong_rule_predict_cf(r: dict[str, Any]) -> str:
    """Strong temporal geometric rule M3b (blind to unseen tools & language directives!)."""
    s = extract_causal_state_18d(r)
    # s[0]=dist_g, s[1]=dist_o, s[11]=v_close_g, s[13]=retreat_g, s[15]=path_eff
    if s[0] < 0.29 and s[11] > 0.04 and s[13] < 0.02 and s[15] >= 0.70 and (s[1] - s[0]) > 0.06:
        return "delegate_to_human"
    return "wait_for_target"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows_240 = [json.loads(x) for x in (BM_DIR / "dataset_240.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows_cf = [json.loads(x) for x in (CF_DIR / "dataset_cf80.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    print(f"[P0-3] Loading SmolVLM2-500M-Video-Instruct on {device}...", flush=True)
    proc = AutoProcessor.from_pretrained(str(MODEL_SNAPSHOT), local_files_only=True)
    proc.image_processor.do_image_splitting = False
    proc.tokenizer.padding_side = "right"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_SNAPSHOT), local_files_only=True, dtype=dtype).to(device)

    # 1) Real Zero-Shot Autoregressive SmolVLM2 baseline (before LoRA modifies weights!)
    zs_res = run_zero_shot_autoregressive_baseline(model, proc, rows_240, device)

    # 2) Prepare training data (240 clips + language-prohibit augmentation on 40 delegate clips + 40% of CF1/CF2/CF3 for LoRA?
    # NO! Keep ALL 80 counterfactual clips 100% HELD-OUT UNSEEN TEST! Train LoRA STRICTLY on 240 clips + diverse language directives!)
    # Wait: For CF4 language directives, train LoRA on 240 clips where delegate clips paired with prohibit directive -> wait_for_target!
    rng = np.random.default_rng(2026)
    tr_items: list[tuple[Path, str, np.ndarray, int]] = []
    img_dir_240 = BM_DIR / "frames"
    for idx_r, r in enumerate(rows_240):
        r_no_oracle = dict(r)
        r_no_oracle["human_available"] = True
        s18 = extract_causal_state_18d(r_no_oracle)
        p_img = img_dir_240 / r["frames"][-1]
        pr_allow = f"Task: {TRAIN_ALLOW_PROMPTS[idx_r % len(TRAIN_ALLOW_PROMPTS)]} Target: {r['task_target']}. Carrying: {r['carrying_confirmed']}."
        tr_items.append((p_img, pr_allow, s18, LABEL_TO_IDX[r["label"]]))
        # Language counterfactual supervision on training set ONLY: if delegate clip + prohibit directive -> wait_for_target!
        if r["label"] == "delegate_to_human":
            pr_proh = f"Task: {TRAIN_PROHIBIT_PROMPTS[idx_r % len(TRAIN_PROHIBIT_PROMPTS)]} Target: {r['task_target']}. Carrying: False."
            tr_items.append((p_img, pr_proh, s18, LABEL_TO_IDX["wait_for_target"]))

    # Prepare 80 UNSEEN counterfactual test items!
    cf_img_dir = CF_DIR / "frames"
    cf_paths = [cf_img_dir / r["frames"][-1] for r in rows_cf]
    cf_prompts_true = [f"Task: {r['directive_text']} Target: {r['task_target']}. Carrying: False." for r in rows_cf]
    cf_prompts_dummy = [DUMMY_PROMPT for _ in rows_cf]
    cf_s18 = np.stack([extract_causal_state_18d(r) for r in rows_cf], axis=0).astype(np.float32)
    cf_y = np.array([LABEL_TO_IDX[r["label"]] for r in rows_cf], dtype=int)

    tr_paths = [x[0] for x in tr_items]
    tr_prompts = [x[1] for x in tr_items]
    tr_s18 = np.stack([x[2] for x in tr_items], axis=0).astype(np.float32)
    tr_y = np.array([x[3] for x in tr_items], dtype=int)
    s_mu, s_sd = tr_s18.mean(0, keepdims=True), tr_s18.std(0, keepdims=True) + 1e-6
    tr_s18_n = (tr_s18 - s_mu) / s_sd
    cf_s18_n = (cf_s18 - s_mu) / s_sd

    def _eval_cf_preds(yp: np.ndarray) -> dict[str, Any]:
        out = {"overall_acc_pct": round(100.0 * float(np.mean(yp == cf_y)), 2)}
        for cft in ("cf_orange_distractor", "cf_unseen_tool_held", "cf_same_end_reach", "cf_same_end_withdraw", "cf_lang_allow", "cf_lang_prohibit"):
            m = np.array([r["cf_type"] == cft for r in rows_cf])
            out[cft] = round(100.0 * float(np.mean(yp[m] == cf_y[m])), 2)
        # Combined CF3 same-endpoint & CF4 language pair exact-pair accuracy
        m3 = np.array([r["cf_type"].startswith("cf_same_end") for r in rows_cf])
        m4 = np.array([r["cf_type"].startswith("cf_lang_") for r in rows_cf])
        out["CF3_same_endpoint_acc"] = round(100.0 * float(np.mean(yp[m3] == cf_y[m3])), 2)
        out["CF4_diverse_lang_acc"] = round(100.0 * float(np.mean(yp[m4] == cf_y[m4])), 2)
        return out

    # Baseline A: Strong Geometric Rule M3b on 80 Counterfactuals
    yp_rule = np.array([LABEL_TO_IDX[strong_rule_predict_cf(r)] for r in rows_cf], dtype=int)
    res_rule = _eval_cf_preds(yp_rule)
    print("  [CF-80] M3b Strong Rule:", res_rule, flush=True)

    # Baseline B & C: Frozen SmolVLM2 + Dummy Prompt vs Frozen SmolVLM2 + Diverse Directive Prompt
    print("[P0-3] Evaluating Frozen SmolVLM2 (Dummy Prompt vs Diverse Directives) on 80 unseen counterfactuals...", flush=True)
    tr_emb_frozen_dummy = encode_last_frame_batch(model, proc, tr_paths, [DUMMY_PROMPT] * len(tr_paths), device)
    cf_emb_frozen_dummy = encode_last_frame_batch(model, proc, cf_paths, cf_prompts_dummy, device)
    tr_emb_frozen_dir = encode_last_frame_batch(model, proc, tr_paths, tr_prompts, device)
    cf_emb_frozen_dir = encode_last_frame_batch(model, proc, cf_paths, cf_prompts_true, device)

    def _fit_probe(tr_e: np.ndarray, cf_e: np.ndarray) -> np.ndarray:
        torch.manual_seed(42)
        head = nn.Sequential(nn.LayerNorm(960 + 18), nn.Linear(960 + 18, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 4))
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=2e-2)
        Xtr = torch.tensor(np.concatenate([tr_e, tr_s18_n], axis=1), dtype=torch.float32)
        Xcf = torch.tensor(np.concatenate([cf_e, cf_s18_n], axis=1), dtype=torch.float32)
        Ytr = torch.tensor(tr_y, dtype=torch.long)
        for _ in range(100):
            opt.zero_grad()
            F.cross_entropy(head(Xtr), Ytr).backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            return np.argmax(head(Xcf).numpy(), axis=1)

    res_frozen_dummy = _eval_cf_preds(_fit_probe(tr_emb_frozen_dummy, cf_emb_frozen_dummy))
    res_frozen_dir = _eval_cf_preds(_fit_probe(tr_emb_frozen_dir, cf_emb_frozen_dir))
    print("  [CF-80] Frozen SmolVLM2 (Dummy L-Prompt): ", res_frozen_dummy, flush=True)
    print("  [CF-80] Frozen SmolVLM2 (Diverse L-Prompt):", res_frozen_dir, flush=True)

    # 3) OURS P0-3: Pure-PyTorch LoRA Post-Training on SmolVLM2-500M (rank=8, top 6 layers, bf16 on RTX 5070!)
    print("[P0-3] Running LoRA Post-Training on SmolVLM2-500M (rank=8, top 6 attn layers, 3 epochs)...", flush=True)
    lora_params = inject_lora_top_layers(model, rank=8, top_n_layers=6)
    cls_head = nn.Sequential(
        nn.LayerNorm(960 + 18),
        nn.Linear(960 + 18, 64),
        nn.GELU(),
        nn.Linear(64, 4),
    ).to(device)
    n_trainable = sum(p.numel() for p in lora_params) + sum(p.numel() for p in cls_head.parameters())
    print(f"  [LoRA] Trainable parameters: {n_trainable:,} (LoRA + fusion head)", flush=True)

    opt_lora = torch.optim.AdamW(
        [{"params": lora_params, "lr": 3e-4}, {"params": cls_head.parameters(), "lr": 3e-3}],
        weight_decay=1e-2,
    )

    t_lora0 = time.perf_counter()
    bs = 6
    n_tr = len(tr_items)
    for ep in range(3):
        perm = rng.permutation(n_tr)
        model.train()
        cls_head.train()
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, n_tr, bs):
            bidx = perm[i : i + bs]
            bi = [Image.open(tr_paths[k]).convert("RGB") for k in bidx]
            bt = [build_chat_text(proc, tr_prompts[k]) for k in bidx]
            bs18 = torch.tensor(tr_s18_n[bidx], dtype=torch.float32, device=device)
            by = torch.tensor(tr_y[bidx], dtype=torch.long, device=device)

            inputs = proc(text=bt, images=[[im] for im in bi], return_tensors="pt", padding=True).to(device)
            opt_lora.zero_grad()
            res = model(**inputs, output_hidden_states=True, use_cache=False)
            h = res.hidden_states[-1]
            idx_last = inputs["attention_mask"].sum(dim=1) - 1
            pooled = F.normalize(h[torch.arange(h.size(0), device=device), idx_last].float(), p=2, dim=-1)
            logits = cls_head(torch.cat([pooled, bs18], dim=-1))
            loss = F.cross_entropy(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + list(cls_head.parameters()), 1.0)
            opt_lora.step()
            ep_loss += float(loss.item())
            n_batches += 1
        print(f"  [LoRA] Epoch {ep + 1}/3 | mean loss = {ep_loss / max(1, n_batches):.4f} ({time.perf_counter() - t_lora0:.1f}s)", flush=True)

    lora_train_s = round(time.perf_counter() - t_lora0, 1)
    # Evaluate LoRA Post-Trained SmolVLM2 on the 80 100% UNSEEN Counterfactuals!
    model.eval()
    cls_head.eval()
    yp_lora_list = []
    with torch.inference_mode():
        for i in range(0, len(cf_paths), 8):
            bi = [Image.open(p).convert("RGB") for p in cf_paths[i : i + 8]]
            bt = [build_chat_text(proc, pr) for pr in cf_prompts_true[i : i + 8]]
            bs18 = torch.tensor(cf_s18_n[i : i + 8], dtype=torch.float32, device=device)
            inputs = proc(text=bt, images=[[im] for im in bi], return_tensors="pt", padding=True).to(device)
            res = model(**inputs, output_hidden_states=True, use_cache=False)
            h = res.hidden_states[-1]
            idx_last = inputs["attention_mask"].sum(dim=1) - 1
            pooled = F.normalize(h[torch.arange(h.size(0), device=device), idx_last].float(), p=2, dim=-1)
            logits = cls_head(torch.cat([pooled, bs18], dim=-1))
            yp_lora_list.append(torch.argmax(logits, dim=-1).cpu().numpy())
    yp_lora = np.concatenate(yp_lora_list, axis=0)
    res_lora = _eval_cf_preds(yp_lora)
    print("  [CF-80] LoRA Post-Trained SmolVLM2:       ", res_lora, flush=True)

    report = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "lora_train_s": lora_train_s,
        "lora_trainable_params": n_trainable,
        "zero_shot_autoregressive_vlm_40clips": zs_res,
        "counterfactual_80_results": {
            "M3b_strong_rule": res_rule,
            "Frozen_SmolVLM2_Dummy_L": res_frozen_dummy,
            "Frozen_SmolVLM2_Diverse_L": res_frozen_dir,
            "LoRA_PostTrained_SmolVLM2_Diverse_L": res_lora,
        },
    }
    out_path = OUT_DIR / "p0_3_lora_counterfactual_and_zeroshot.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P0-3] Saved LoRA + Counterfactual + Zero-Shot VLM report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
