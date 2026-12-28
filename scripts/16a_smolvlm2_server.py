"""Stage 3a: Live Local SmolVLM2-500M + Lightweight Semantic Head Inference Server (RTX 5070 CUDA).

Listens on http://127.0.0.1:8780/infer (POST JSON):
  Input:  {"image_b64": "<jpeg>", "state17": [17 floats], "target": "red"|"blue", "carrying": bool, "directive": "allow"|"forbid"}
  Output: {"probs": [4 floats], "action": str, "confidence": float, "entropy": float, "latency_ms": float}
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(r"D:\jaka_vla_paper")
MODEL_SNAPSHOT = Path(
    r"C:\Users\GPX\.cache\huggingface\hub\models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct\snapshots\7b375e1b73b11138ff12fe22c8f2822d8fe03467"
)
HEAD_PATH = ROOT / "models" / "smolvlm2_visual_gate_v3.npz"
KIN_PATH = ROOT / "models" / "intent_slow_obs17_v2.npz"
LABELS = ("continue_robot_grasp", "carry_to_place", "wait_for_target", "delegate_to_human")


def build_prompt(target: str, carrying: bool, directive: str) -> str:
    if directive == "forbid":
        inst = "Operator command: do not delegate any object to me; wait safely or finish sorting yourself."
    else:
        inst = "Collaborate on the moving conveyor. Delegate only if the operator reaches with an EMPTY hand; wait if the hand holds any tool or hesitates."
    phase = "carrying_to_drop_zone" if carrying else "approaching_moving_ball"
    return f"{inst} Active target: {target}. Robot phase: {phase}. Decide collaborative action."


class SmolVLM2LiveEngine:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(str(MODEL_SNAPSHOT), local_files_only=True)
        self.processor.image_processor.do_image_splitting = False
        self.processor.tokenizer.padding_side = "right"
        self.model = AutoModelForImageTextToText.from_pretrained(
            str(MODEL_SNAPSHOT), local_files_only=True,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()

        raw = np.load(HEAD_PATH)
        self.n_members = int(raw["n_members"][0])
        self.members = []
        for i in range(self.n_members):
            self.members.append({
                "ln_w": raw[f"m{i}_0.weight"].astype(np.float32),
                "ln_b": raw[f"m{i}_0.bias"].astype(np.float32),
                "fc1_w": raw[f"m{i}_1.weight"].astype(np.float32),
                "fc1_b": raw[f"m{i}_1.bias"].astype(np.float32),
                "fc2_w": raw[f"m{i}_4.weight"].astype(np.float32),
                "fc2_b": raw[f"m{i}_4.bias"].astype(np.float32),
            })
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from paper_hrc.intent_slow_system import load_ensemble_bundle, predict_ensemble_proba
        self.kin_bundle = load_ensemble_bundle(KIN_PATH)
        self._predict_kin = predict_ensemble_proba
        # Warmup
        im = Image.new("RGB", (384, 384), (200, 200, 200))
        self.infer(im, np.zeros(17, np.float32), "red", False, "allow")
        print(f"[SmolVLM2 Server] Ready (Factorized SmolVLM2 Gate + Obs17) on {self.device}", flush=True)

    def infer(self, img: Image.Image, state17: np.ndarray, target: str, carrying: bool, directive: str) -> dict:
        t0 = time.perf_counter()
        prompt = build_prompt(target, carrying, directive)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = self.processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = self.processor(text=[txt], images=[[img]], padding=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.model(**inputs, return_dict=True, use_cache=False)
            hidden = out.last_hidden_state.float()
            length = int(inputs["attention_mask"].sum().item())
            emb = torch.nn.functional.normalize(hidden[0, length - 1 : length], p=2.0, dim=1).cpu().numpy().astype(np.float32)
        if self.device == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        # 1. SmolVLM2 visual-language gate: P(empty_hand & allow_directive | I_t, L_t)
        p_vlm_ok = 0.0
        for m in self.members:
            h = (emb - emb.mean(axis=1, keepdims=True)) / np.sqrt(emb.var(axis=1, keepdims=True) + 1e-5)
            h = h * m["ln_w"] + m["ln_b"]
            h = h @ m["fc1_w"].T + m["fc1_b"]
            h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
            z = float((h @ m["fc2_w"].T + m["fc2_b"])[0, 0])
            p_vlm_ok += 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
        p_vlm_ok /= self.n_members

        # 2. Strictly observable 17-D kinematic head: P_kin(a | s_17)
        p_kin = self._predict_kin(self.kin_bundle, state17[None, :], None)[0].astype(np.float64)

        # 3. Probabilistic semantic gating: delegate requires BOTH kinematic commitment AND SmolVLM2 visual-language approval!
        probs = p_kin.copy()
        del_p = probs[3]
        probs[3] = del_p * p_vlm_ok
        probs[2] = probs[2] + del_p * (1.0 - p_vlm_ok)
        probs = probs / max(float(np.sum(probs)), 1e-9)

        idx = int(np.argmax(probs))
        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0))) / math.log(4.0))
        return {
            "probs": [round(float(p), 5) for p in probs],
            "p_vlm_ok": round(float(p_vlm_ok), 4),
            "action": LABELS[idx],
            "confidence": round(float(probs[idx]), 4),
            "entropy": round(ent, 4),
            "latency_ms": round(lat_ms, 2),
        }


ENGINE: SmolVLM2LiveEngine | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def do_POST(self):
        if self.path == "/infer":
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            img_bytes = base64.b64decode(req["image_b64"])
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            st = np.asarray(req["state17"], dtype=np.float32)
            res = ENGINE.infer(img, st, str(req["target"]), bool(req["carrying"]), str(req.get("directive", "allow")))
            img.close()
            body = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def main() -> None:
    global ENGINE
    ENGINE = SmolVLM2LiveEngine()
    srv = HTTPServer(("127.0.0.1", 8780), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
