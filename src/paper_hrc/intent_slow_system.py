"""Phase 3: Causal Spatio-Temporal Multimodal Collaborative Intent Slow System.

Key components:
1. 18-D unified causal kinematic & task-ledger state extraction (0.8 s / 5-point aligned).
2. Structured temporal decomposition of frozen SmolVLM2-500M 5-frame embeddings:
   - current visual-language context (e_t)
   - 0.8 s visual motion delta (e_t - e_{t-0.8})
   - second-order visual curvature/oscillation ((e_t - e_{t-0.4}) - (e_{t-0.4} - e_{t-0.8}))
3. Multi-seed LayerNorm+GELU MLP ensemble with out-of-fold Temperature Scaling calibration.
4. Stateful TemporalCommitmentFilter (Bayesian log-odds belief smoothing + entropy gate)
   with human-readable structured CoT rationale output for real-time HUD & closed-loop control.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Pure-NumPy inference works inside Isaac Sim Python without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from paper_hrc.kinematics import segment_distance


CANONICAL_LABELS = (
    "continue_robot_grasp",
    "carry_to_place",
    "wait_for_target",
    "delegate_to_human",
)
LABEL_TO_IDX = {k: i for i, k in enumerate(CANONICAL_LABELS)}
HORIZON_S = 0.8
OFFSETS_S = np.array([-0.8, -0.6, -0.4, -0.2, 0.0], dtype=float)


def extract_causal_state_18d(
    row: dict[str, Any],
    *,
    pos_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Strictly causal 18-D observable state: 9 static + 7 aligned 0.8 s motion + 2 scale-free radial directions."""
    t = np.asarray(row["times_s"], dtype=float)
    hand = np.asarray(row["human_positions"], dtype=float).copy()
    if pos_noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        hand = hand + gen.normal(0.0, float(pos_noise_std), size=hand.shape)

    work = hand + np.array([0.0, 0.11, 0.0], dtype=float)
    goal = np.asarray(row["target_a"] if row["task_target"] == "red" else row["target_b"], dtype=float)
    other = np.asarray(row["target_b"] if row["task_target"] == "red" else row["target_a"], dtype=float)
    tcp = np.asarray(row["robot_tcp"], dtype=float)

    dg_all = np.linalg.norm(work - goal[None, :], axis=1)
    do_all = np.linalg.norm(work - other[None, :], axis=1)
    axis_dist = segment_distance(
        tcp + 0.1 * (goal - tcp),
        tcp + 0.95 * (goal - tcp),
        hand[-1] - np.array([0.0, 0.11, 0.0]),
        hand[-1] + np.array([0.0, 0.11, 0.0]),
    )

    static9 = np.array(
        [
            float(dg_all[-1]),
            float(do_all[-1]),
            float(np.linalg.norm(tcp - goal) - dg_all[-1]),
            float(axis_dist),
            float(row["task_target"] == "blue"),
            float(bool(row["has_robot_target"])),
            float(bool(row["carrying_confirmed"])),
            float(bool(row["human_available"])),
            float(row["target_owner"] == "human"),
        ],
        dtype=float,
    )

    # Interpolate strictly within past [t_now - 0.8, t_now]
    t_now = float(t[-1])
    grid = t_now + OFFSETS_S
    w5 = np.stack([np.interp(grid, t, work[:, j]) for j in range(3)], axis=1)
    dg5 = np.linalg.norm(w5 - goal[None, :], axis=1)
    do5 = np.linalg.norm(w5 - other[None, :], axis=1)
    path_len = float(np.linalg.norm(np.diff(w5, axis=0), axis=1).sum())
    net_disp = float(np.linalg.norm(w5[-1] - w5[0]))

    path_speed = path_len / HORIZON_S
    net_speed = net_disp / HORIZON_S
    goal_close = float((dg5[0] - dg5[-1]) / HORIZON_S)
    other_close = float((do5[0] - do5[-1]) / HORIZON_S)
    goal_retreat = float(dg5[-1] - np.min(dg5))
    other_retreat = float(do5[-1] - np.min(do5))
    path_eff = float(net_disp / path_len) if path_len > 1e-9 else 0.0
    dir_goal = float(np.clip(goal_close / max(path_speed, 1e-6), -1.0, 1.0)) if path_speed > 1e-4 else 0.0
    dir_other = float(np.clip(other_close / max(path_speed, 1e-6), -1.0, 1.0)) if path_speed > 1e-4 else 0.0

    hist9 = np.array(
        [path_speed, net_speed, goal_close, other_close, goal_retreat, other_retreat, path_eff, dir_goal, dir_other],
        dtype=float,
    )
    return np.concatenate([static9, hist9]).astype(np.float32)


def decompose_vlm_5frame(emb_4800: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose (N, 4800) = 5 x 960 SmolVLM2-500M sequence into (e_cur, e_delta, e_osc)."""
    arr = np.asarray(emb_4800, dtype=np.float32)
    N = arr.shape[0]
    seq = arr.reshape(N, 5, 960)
    e_cur = seq[:, 4, :]
    e_delta = seq[:, 4, :] - seq[:, 0, :]
    e_osc = (seq[:, 4, :] - seq[:, 2, :]) - (seq[:, 2, :] - seq[:, 0, :])
    return e_cur, e_delta, e_osc


def fit_pca(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0).astype(np.float32)
    Xc = X - mu
    _, sv, vh = np.linalg.svd(Xc, full_matrices=False)
    rank = int(np.sum(sv > 1e-6))
    dim = min(k, rank)
    basis = vh[:dim].astype(np.float32)
    return mu, basis


def apply_pca(X: np.ndarray, mu: np.ndarray, basis: np.ndarray) -> np.ndarray:
    if basis.size == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float32)
    return ((X - mu) @ basis.T).astype(np.float32)


if nn is not None:
    class _IntentMLP(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.15) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 4),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)
else:
    _IntentMLP = None  # type: ignore[assignment]


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float64)


def fit_temperature_nll(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Grid + golden-section search minimizing calibrated NLL on out-of-fold validation logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 5.0, 80):
        p = softmax_np(z, float(t))
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    # Local refinement
    for t in np.linspace(max(0.2, best_t * 0.8), best_t * 1.25, 40):
        p = softmax_np(z, float(t))
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return float(best_t)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    confs = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    accs = (preds == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(y)) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    cm = np.zeros((4, 4), dtype=int)
    for a, b in zip(yt, yp):
        cm[a, b] += 1
    per_class = {}
    f1s, recs = [], []
    for i, name in enumerate(CANONICAL_LABELS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[name] = {"support": sup, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        if sup > 0:
            f1s.append(f1)
            recs.append(rec)
    out = {
        "n": int(len(yt)),
        "accuracy": round(float(np.mean(yt == yp)), 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "balanced_accuracy": round(float(np.mean(recs)) if recs else 0.0, 4),
        "delegate_precision": per_class["delegate_to_human"]["precision"],
        "delegate_recall": per_class["delegate_to_human"]["recall"],
        "delegate_f1": per_class["delegate_to_human"]["f1"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
    if probs is not None:
        out["ece"] = round(compute_ece(probs, yt), 4)
        p_clip = np.clip(probs[np.arange(len(yt)), yt], 1e-9, 1.0)
        out["nll"] = round(float(-np.mean(np.log(p_clip))), 4)
    return out


class MultimodalFeatureTransform:
    """Strictly train-side fitted feature transform supporting all ablation variants."""

    def __init__(self, variant: str) -> None:
        self.variant = variant
        self.pcas: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.mean: np.ndarray = np.zeros(0, dtype=np.float32)
        self.std: np.ndarray = np.ones(0, dtype=np.float32)
        self.active: np.ndarray = np.ones(0, dtype=bool)

    def _raw_concat(self, state: np.ndarray, emb: np.ndarray | None, fit: bool) -> np.ndarray:
        parts = []
        if self.variant != "vlm_visual_only":
            if self.variant == "vlm_single_frame":
                parts.append(state[:, :9])
            else:
                parts.append(state)

        if emb is not None:
            if self.variant in {"temporal_diff_vlm", "vlm_visual_only", "blank_temporal_diff"}:
                e_cur, e_delta, e_osc = decompose_vlm_5frame(emb)
                for key, mat, k in [("cur", e_cur, 6), ("delta", e_delta, 6), ("osc", e_osc, 4)]:
                    if fit:
                        self.pcas[key] = fit_pca(mat, k)
                    parts.append(apply_pca(mat, *self.pcas[key]))
            else:
                # Flat PCA (single-frame 960, legacy 3-frame 2880, or flat 5-frame 4800)
                k = 8
                if fit:
                    self.pcas["flat"] = fit_pca(emb, k)
                parts.append(apply_pca(emb, *self.pcas["flat"]))

        return np.concatenate(parts, axis=1).astype(np.float32)

    def fit_transform(self, state: np.ndarray, emb: np.ndarray | None) -> np.ndarray:
        Z = self._raw_concat(state, emb, fit=True)
        self.mean = Z.mean(axis=0).astype(np.float32)
        sd = Z.std(axis=0).astype(np.float32)
        self.active = sd > 1e-6
        self.std = np.maximum(sd, 0.1).astype(np.float32)
        return ((Z - self.mean) / self.std)[:, self.active].astype(np.float32)

    def transform(self, state: np.ndarray, emb: np.ndarray | None) -> np.ndarray:
        Z = self._raw_concat(state, emb, fit=False)
        return ((Z - self.mean) / self.std)[:, self.active].astype(np.float32)


def train_calibrated_ensemble(
    state: np.ndarray,
    emb: np.ndarray | None,
    y: np.ndarray,
    sample_weights: np.ndarray,
    *,
    variant: str,
    seeds: tuple[int, ...] = (20261123, 20261124, 20261125, 20261126, 20261127),
    hidden: int = 32,
    epochs: int = 220,
    lr: float = 0.008,
    weight_decay: float = 0.02,
    dropout: float = 0.15,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Train M-member LayerNorm+GELU ensemble on CPU deterministically."""
    tfm = MultimodalFeatureTransform(variant)
    X = tfm.fit_transform(state, emb)
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    sw_t = torch.tensor(sample_weights, dtype=torch.float32)

    counts = np.bincount(y, weights=sample_weights, minlength=4)
    counts = np.maximum(counts, 1e-6)
    cw = torch.tensor(float(sample_weights.sum()) / (4.0 * counts), dtype=torch.float32)

    members = []
    for sd in seeds:
        torch.manual_seed(int(sd))
        model = _IntentMLP(X.shape[1], hidden=hidden, dropout=dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = model(X_t)
            loss = (F.cross_entropy(logits, y_t, weight=cw, reduction="none") * sw_t).sum() / sw_t.sum()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        members.append({k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()})

    return {
        "variant": variant,
        "hidden": hidden,
        "temperature": float(temperature),
        "seeds": list(seeds),
        "tfm": tfm,
        "members": members,
    }


def predict_ensemble_logits(bundle: dict[str, Any], state: np.ndarray, emb: np.ndarray | None) -> np.ndarray:
    """Pure-NumPy forward pass through LayerNorm -> Linear -> GELU -> Linear ensemble (averaged logits)."""
    X = bundle["tfm"].transform(state, emb)
    logits_sum = np.zeros((X.shape[0], 4), dtype=np.float64)
    for m in bundle["members"]:
        # LayerNorm
        ln_w, ln_b = m["net.0.weight"], m["net.0.bias"]
        mu = X.mean(axis=1, keepdims=True)
        var = X.var(axis=1, keepdims=True)
        xn = (X - mu) / np.sqrt(var + 1e-5) * ln_w + ln_b
        # Linear 1 + exact GELU
        h = xn @ m["net.1.weight"].T + m["net.1.bias"]
        # Exact PyTorch GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        h = 0.5 * h * (1.0 + np.vectorize(math.erf)(h / math.sqrt(2.0)))
        # Linear 2
        out = h @ m["net.4.weight"].T + m["net.4.bias"]
        logits_sum += out
    return (logits_sum / len(bundle["members"])).astype(np.float64)


def predict_ensemble_proba(bundle: dict[str, Any], state: np.ndarray, emb: np.ndarray | None) -> np.ndarray:
    logits = predict_ensemble_logits(bundle, state, emb)
    return softmax_np(logits, temperature=bundle["temperature"])


def save_ensemble_bundle(bundle: dict[str, Any], path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tfm: MultimodalFeatureTransform = bundle["tfm"]
    payload: dict[str, Any] = {
        "variant": np.array(bundle["variant"]),
        "hidden": np.array(bundle["hidden"], dtype=np.int32),
        "temperature": np.array(bundle["temperature"], dtype=np.float32),
        "num_members": np.array(len(bundle["members"]), dtype=np.int32),
        "mean": tfm.mean,
        "std": tfm.std,
        "active": tfm.active,
        "pca_keys": np.array(list(tfm.pcas.keys())),
    }
    for pk, (pmu, pbasis) in tfm.pcas.items():
        payload[f"pca_{pk}_mu"] = pmu
        payload[f"pca_{pk}_basis"] = pbasis
    for mi, m in enumerate(bundle["members"]):
        for k, v in m.items():
            payload[f"m{mi}_{k}"] = v
    np.savez_compressed(str(path), **payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ensemble_bundle(path: str | Path) -> dict[str, Any]:
    data = np.load(str(path), allow_pickle=False)
    variant = str(data["variant"].item())
    tfm = MultimodalFeatureTransform(variant)
    tfm.mean = data["mean"].astype(np.float32)
    tfm.std = data["std"].astype(np.float32)
    tfm.active = data["active"].astype(bool)
    for pk in data["pca_keys"].tolist():
        tfm.pcas[str(pk)] = (data[f"pca_{pk}_mu"].astype(np.float32), data[f"pca_{pk}_basis"].astype(np.float32))
    n_m = int(data["num_members"].item())
    members = []
    for mi in range(n_m):
        members.append({
            "net.0.weight": data[f"m{mi}_net.0.weight"],
            "net.0.bias": data[f"m{mi}_net.0.bias"],
            "net.1.weight": data[f"m{mi}_net.1.weight"],
            "net.1.bias": data[f"m{mi}_net.1.bias"],
            "net.4.weight": data[f"m{mi}_net.4.weight"],
            "net.4.bias": data[f"m{mi}_net.4.bias"],
        })
    return {
        "variant": variant,
        "hidden": int(data["hidden"].item()),
        "temperature": float(data["temperature"].item()),
        "tfm": tfm,
        "members": members,
    }


@dataclass
class FilteredIntentOutput:
    raw_action: str
    filtered_action: str
    belief: np.ndarray
    commitment_score: float
    entropy_norm: float
    reason: str
    cot_summary_zh: str


class TemporalCommitmentFilter:
    """Bayesian log-odds temporal belief smoothing + uncertainty-aware hysteresis gate.

    Eliminates single-window jitter and premature false delegations during human
    hesitation/withdrawal, while generating structured CoT rationales for HUD display.
    """

    def __init__(
        self,
        *,
        decay_gamma: float = 0.45,
        delegate_threshold: float = 0.72,
        entropy_max: float = 0.62,
        confirm_steps: int = 2,
    ) -> None:
        self.decay_gamma = float(decay_gamma)
        self.delegate_threshold = float(delegate_threshold)
        self.entropy_max = float(entropy_max)
        self.confirm_steps = max(1, int(confirm_steps))
        self.belief = np.full(4, 0.25, dtype=np.float64)
        self.delegate_streak = 0
        self.initialized = False

    def reset(self) -> None:
        self.belief = np.full(4, 0.25, dtype=np.float64)
        self.delegate_streak = 0
        self.initialized = False

    def step(
        self,
        probs: np.ndarray,
        *,
        target_id: str | None,
        target_owner: str,
        human_available: bool,
        carrying_confirmed: bool,
        has_robot_target: bool,
        approach_speed: float = 0.0,
        path_efficiency: float = 1.0,
    ) -> FilteredIntentOutput:
        p = np.clip(np.asarray(probs, dtype=np.float64).reshape(4), 1e-6, 1.0)
        p = p / p.sum()
        if not self.initialized:
            self.belief = p.copy()
            self.initialized = True
        else:
            log_b = self.decay_gamma * np.log(np.clip(self.belief, 1e-6, 1.0)) + (1.0 - self.decay_gamma) * np.log(p)
            log_b -= np.max(log_b)
            b = np.exp(log_b)
            self.belief = b / np.sum(b)

        raw_idx = int(np.argmax(p))
        raw_action = CANONICAL_LABELS[raw_idx]
        ent = float(-np.sum(self.belief * np.log(np.clip(self.belief, 1e-9, 1.0))) / math.log(4.0))
        commit = float(self.belief[LABEL_TO_IDX["delegate_to_human"]])

        # Hard task-ledger constraints (fail-closed)
        if carrying_confirmed:
            self.delegate_streak = 0
            return FilteredIntentOutput(
                raw_action, "carry_to_place", self.belief.copy(), commit, ent,
                "carrying_confirmed", f"已夹持目标({target_id})，继续搬运至共享放置区。",
            )
        if not has_robot_target or target_owner == "human":
            self.delegate_streak = 0
            return FilteredIntentOutput(
                raw_action, "wait_for_target", self.belief.copy(), commit, ent,
                "target_owned_by_human_or_absent", f"目标({target_id})已归人工负责或暂无任务，保持等待不抢夺。",
            )

        best_idx = int(np.argmax(self.belief))
        cand_action = CANONICAL_LABELS[best_idx]
        if cand_action == "carry_to_place":
            self.delegate_streak = 0
            return FilteredIntentOutput(
                raw_action, "wait_for_target", self.belief.copy(), commit, ent,
                "carry_without_holding_blocked", "未确认夹持物体，拦截异常搬运输出并安全等待。",
            )

        if cand_action == "delegate_to_human":
            if not human_available:
                self.delegate_streak = 0
                return FilteredIntentOutput(
                    raw_action, "wait_for_target", self.belief.copy(), commit, ent,
                    "human_busy_blocked", f"人工当前忙碌不可接手，拦截对{target_id}的委派并保持等待。",
                )
            if commit < self.delegate_threshold or ent > self.entropy_max:
                self.delegate_streak = 0
                return FilteredIntentOutput(
                    raw_action, "wait_for_target", self.belief.copy(), commit, ent,
                    "ambiguous_high_entropy_hold", f"人手意图不确定(承诺度={commit:.2f}, 熵={ent:.2f})，暂缓委派保持等待。",
                )
            self.delegate_streak += 1
            if self.delegate_streak < self.confirm_steps:
                return FilteredIntentOutput(
                    raw_action, "wait_for_target", self.belief.copy(), commit, ent,
                    f"hysteresis_confirm_{self.delegate_streak}_of_{self.confirm_steps}",
                    f"检测到人手接近{target_id}(承诺度={commit:.2f})，滞回确认 {self.delegate_streak}/{self.confirm_steps}。",
                )
            return FilteredIntentOutput(
                raw_action, "delegate_to_human", self.belief.copy(), commit, ent,
                "sustained_commitment_authorized",
                f"确认人手持续逼近{target_id}(逼近速度={approach_speed:.2f}m/s, 承诺度={commit:.2f}) → 授权委派给人！",
            )

        self.delegate_streak = 0
        if cand_action == "wait_for_target":
            cot = f"共享区内趋势未明或人手犹豫/撤回(路径效率={path_efficiency:.2f}, 熵={ent:.2f}) → 策略等待，避免误委派。"
        else:
            cot = f"通道清晰或人手转向异目标(继续置信度={self.belief[0]:.2f}) → 继续推进机器人抓取({target_id})。"
        return FilteredIntentOutput(raw_action, cand_action, self.belief.copy(), commit, ent, "filtered_belief_valid", cot)
