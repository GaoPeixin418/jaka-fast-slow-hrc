"""Stage 2: Encode Real Isaac Sim Articulated-Hand + Diverse-Tool Dataset with Frozen SmolVLM2-500M
on RTX 5070 GPU and Train:
  1. `models/smolvlm2_closedloop_head_v3.npz` (SmolVLM2 960-D -> PCA-20 + 17-D strictly observable kinematics)
  2. `models/traj_only_head_v3.npz`           (17-D kinematics only, for exact No_VLM_Vision ablation)

Evaluates zero-shot generalization on the 40 held-out clips featuring:
  - 2 UNSEEN tools ('caliper_green', 'scanner_purple') never present in training
  - Empty hand + UNSEEN tabletop distractor tools (proving anti-shortcut hand-occupancy understanding!)
  - Verbal 'do not delegate' directives
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    HORIZON_S,
    LABEL_TO_IDX,
    OFFSETS_S,
    classification_metrics,
    fit_pca,
    apply_pca,
    fit_temperature_nll,
    softmax_np,
    _IntentMLP,
)
from paper_hrc.kinematics import segment_distance

MODEL_SNAPSHOT = Path(
    r"C:\Users\GPX\.cache\huggingface\hub\models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct\snapshots\7b375e1b73b11138ff12fe22c8f2822d8fe03467"
)
DATA_DIR = ROOT / "experiments" / "phase11_unified_smolvlm_closedloop" / "dataset"
OUT_DIR = ROOT / "experiments" / "phase11_unified_smolvlm_closedloop"
MODEL_DIR = ROOT / "models"


def build_instruction_prompt(target: str, carrying: bool, directive: str) -> str:
    if directive == "forbid":
        inst = "Operator command: do not delegate any object to me; wait safely or finish sorting yourself."
    else:
        inst = "Collaborate on the moving conveyor. Delegate only if the operator reaches with an EMPTY hand; wait if the hand holds any tool or hesitates."
    phase = "carrying_to_drop_zone" if carrying else "approaching_moving_ball"
    return f"{inst} Active target: {target}. Robot phase: {phase}. Decide collaborative action."


def extract_obs17_galilean(row: dict[str, Any]) -> np.ndarray:
    t = np.asarray(row["times_s"], dtype=float)
    hand = np.asarray(row["human_positions"], dtype=float)
    work = hand + np.array([0.0, 0.11, 0.0], dtype=float)
    goal = np.asarray(row["target_a"] if row["task_target"] == "red" else row["target_b"], dtype=float)
    other = np.asarray(row["target_b"] if row["task_target"] == "red" else row["target_a"], dtype=float)
    tcp = np.asarray(row["robot_tcp"], dtype=float)
    v_g = np.asarray(row.get("target_vel", [0.0, 0.0, 0.0]), dtype=float)
    v_o = np.asarray(row.get("other_vel", [0.0, 0.0, 0.0]), dtype=float)

    dg_now = float(np.linalg.norm(work[-1] - goal))
    do_now = float(np.linalg.norm(work[-1] - other))
    axis_dist = segment_distance(
        tcp + 0.1 * (goal - tcp), tcp + 0.95 * (goal - tcp),
        hand[-1] - np.array([0.0, 0.11, 0.0]), hand[-1] + np.array([0.0, 0.11, 0.0]),
    )
    static8 = np.array([
        dg_now, do_now, float(np.linalg.norm(tcp - goal) - dg_now), float(axis_dist),
        float(row["task_target"] == "blue"), float(bool(row["has_robot_target"])),
        float(bool(row["carrying_confirmed"])), float(row["target_owner"] == "human"),
    ], dtype=float)

    t_now = float(t[-1])
    grid = t_now + OFFSETS_S
    w5 = np.stack([np.interp(grid, t, work[:, j]) for j in range(3)], axis=1)
    g5 = goal[None, :] + OFFSETS_S[:, None] * v_g[None, :]
    o5 = other[None, :] + OFFSETS_S[:, None] * v_o[None, :]
    rel_g = w5 - g5
    dg5 = np.linalg.norm(rel_g, axis=1)
    do5 = np.linalg.norm(w5 - o5, axis=1)

    path_len = float(np.linalg.norm(np.diff(rel_g, axis=0), axis=1).sum())
    net_disp = float(np.linalg.norm(rel_g[-1] - rel_g[0]))
    path_speed = path_len / HORIZON_S
    net_speed = net_disp / HORIZON_S
    goal_close = float((dg5[0] - dg5[-1]) / HORIZON_S)
    other_close = float((do5[0] - do5[-1]) / HORIZON_S)
    goal_retreat = float(dg5[-1] - np.min(dg5))
    other_retreat = float(do5[-1] - np.min(do5))
    path_eff = float(net_disp / path_len) if path_len > 1e-9 else 0.0
    dir_goal = float(np.clip(goal_close / max(path_speed, 1e-6), -1.0, 1.0)) if path_speed > 1e-4 else 0.0
    dir_other = float(np.clip(other_close / max(path_speed, 1e-6), -1.0, 1.0)) if path_speed > 1e-4 else 0.0
    hist9 = np.array([path_speed, net_speed, goal_close, other_close, goal_retreat, other_retreat, path_eff, dir_goal, dir_other], dtype=float)
    return np.concatenate([static8, hist9]).astype(np.float32)


def encode_smolvlm2(rows: list[dict[str, Any]], device: str = "cuda") -> tuple[np.ndarray, float]:
    processor = AutoProcessor.from_pretrained(str(MODEL_SNAPSHOT), local_files_only=True)
    processor.image_processor.do_image_splitting = False
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        str(MODEL_SNAPSHOT), local_files_only=True,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    embs = []
    lats = []
    bs = 8
    for i in range(0, len(rows), bs):
        batch = rows[i : i + bs]
        imgs = [Image.open(DATA_DIR / r["image_rel"]).convert("RGB") for r in batch]
        texts = []
        for r in batch:
            p = build_instruction_prompt(r["task_target"], bool(r["carrying_confirmed"]), str(r.get("directive", "allow")))
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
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


def train_head(X_tr: np.ndarray, y_tr: np.ndarray, seeds=(101, 102, 103, 104, 105), hidden=48, epochs=240) -> dict[str, Any]:
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=0).astype(np.float32), 0.1)
    Xn = (X_tr - mu) / sd
    Xt = torch.tensor(Xn, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)

    members = []
    for s in seeds:
        torch.manual_seed(s)
        net = _IntentMLP(Xn.shape[1], hidden=hidden, dropout=0.15)
        opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(Xt), yt)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        sd_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
        members.append(sd_np)
    return {"mu": mu, "sd": sd, "members": members}


def predict_head(head: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Xn = (X - head["mu"]) / head["sd"]
    logits = np.zeros((len(Xn), 4), dtype=np.float64)
    for m in head["members"]:
        # LayerNorm -> Linear1 -> GELU -> Linear2
        h = (Xn - Xn.mean(axis=1, keepdims=True)) / np.sqrt(Xn.var(axis=1, keepdims=True) + 1e-5)
        h = h * m["net.0.weight"] + m["net.0.bias"]
        h = h @ m["net.1.weight"].T + m["net.1.bias"]
        h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
        z = h @ m["net.4.weight"].T + m["net.4.bias"]
        logits += z
    logits /= len(head["members"])
    return softmax_np(logits, temperature=1.0)


def save_head_npz(path: Path, head: dict[str, Any], pca_mu: np.ndarray | None = None, pca_basis: np.ndarray | None = None) -> None:
    d: dict[str, Any] = {"mu": head["mu"], "sd": head["sd"], "n_members": np.array([len(head["members"])])}
    if pca_mu is not None and pca_basis is not None:
        d["pca_mu"] = pca_mu
        d["pca_basis"] = pca_basis
    for i, m in enumerate(head["members"]):
        for k, v in m.items():
            d[f"m{i}_{k}"] = v
    np.savez(path, **d)


def main() -> None:
    t0 = time.perf_counter()
    train_rows = [json.loads(l) for l in (DATA_DIR / "train_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in (DATA_DIR / "test_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    all_rows = train_rows + test_rows
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Stage 2] Encoding {len(all_rows)} real Isaac Sim articulated-hand images with SmolVLM2-500M on {device}...", flush=True)
    all_emb, mean_lat_ms = encode_smolvlm2(all_rows, device=device)
    E_tr, E_te = all_emb[: len(train_rows)], all_emb[len(train_rows) :]
    S_tr = np.stack([extract_obs17_galilean(r) for r in train_rows])
    S_te = np.stack([extract_obs17_galilean(r) for r in test_rows])
    y_tr = np.array([LABEL_TO_IDX[r["label"]] for r in train_rows], dtype=int)
    y_te = np.array([LABEL_TO_IDX[r["label"]] for r in test_rows], dtype=int)

    np.savez(OUT_DIR / "smolvlm2_embeddings_v3.npz", E_tr=E_tr, E_te=E_te, S_tr=S_tr, S_te=S_te, y_tr=y_tr, y_te=y_te)

    # Fit PCA strictly on training embeddings
    pca_mu, pca_basis = fit_pca(E_tr, k=20)
    Z_tr = np.concatenate([S_tr, apply_pca(E_tr, pca_mu, pca_basis)], axis=1)
    Z_te = np.concatenate([S_te, apply_pca(E_te, pca_mu, pca_basis)], axis=1)

    head_vlm = train_head(Z_tr, y_tr)
    head_traj = train_head(S_tr, y_tr)

    save_head_npz(MODEL_DIR / "smolvlm2_closedloop_head_v3.npz", head_vlm, pca_mu, pca_basis)
    save_head_npz(MODEL_DIR / "traj_only_head_v3.npz", head_traj)

    p_vlm = predict_head(head_vlm, Z_te)
    p_traj = predict_head(head_traj, S_te)
    pred_vlm = np.argmax(p_vlm, axis=1)
    pred_traj = np.argmax(p_traj, axis=1)

    m_vlm = classification_metrics(y_te, pred_vlm, probs=p_vlm)
    m_traj = classification_metrics(y_te, pred_traj, probs=p_traj)

    # Subset breakdown on the 40 held-out anti-shortcut test clips!
    def _sub_acc(preds: np.ndarray) -> dict[str, str]:
        return {
            "unseen_held_tool_12": f"{int(np.sum(preds[:12] == y_te[:12]))}/12",
            "empty_hand_unseen_table_distractor_12": f"{int(np.sum(preds[12:24] == y_te[12:24]))}/12",
            "verbal_forbid_8": f"{int(np.sum(preds[24:32] == y_te[24:32]))}/8",
            "continue_carry_8": f"{int(np.sum(preds[32:40] == y_te[32:40]))}/8",
        }

    rep = {
        "device": device,
        "smolvlm2_mean_batch_latency_ms": round(mean_lat_ms, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "smolvlm2_plus_obs17": {"overall": m_vlm, "subsets": _sub_acc(pred_vlm)},
        "traj_only_obs17": {"overall": m_traj, "subsets": _sub_acc(pred_traj)},
    }
    (OUT_DIR / "stage2_smolvlm2_head_eval.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  SmolVLM2 + Obs17 | Acc={m_vlm['accuracy']*100:.1f}% F1={m_vlm['macro_f1']*100:.1f}% | {rep['smolvlm2_plus_obs17']['subsets']}", flush=True)
    print(f"  Traj-Only Obs17  | Acc={m_traj['accuracy']*100:.1f}% F1={m_traj['macro_f1']*100:.1f}% | {rep['traj_only_obs17']['subsets']}", flush=True)
    print(f"[DONE] Saved models & Stage 2 report in {rep['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
