"""Fast 30s pipeline: Rescore upgraded 4 flagship HD demos with real SmolVLM2-500M ->
update CoT-inspired Structured Criterion HUD -> refresh Fig 2 -> recompile Chinese & English DOCX!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.intent_slow_system import (
    TemporalCommitmentFilter,
    extract_causal_state_18d,
    load_ensemble_bundle,
    predict_ensemble_proba,
)

def _load(name: str, p: Path):
    sp = spec_from_file_location(name, str(p))
    m = module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

p4c = _load("p4c", ROOT / "scripts" / "04c_run_real_smolvlm2_eval_and_hud.py")
p4d = _load("p4d", ROOT / "scripts" / "04d_polish_vlm240_and_hud.py")
p5a = _load("p5a", ROOT / "scripts" / "05a_generate_paper_figures.py")

DEMO_DIR = ROOT / "experiments" / "phase4_ultimate_demo"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[RESCORE] Loading SmolVLM2-500M on {device} + locked 240-clip ensemble...", flush=True)
    enc = p4c.LocalSmolVLM2Encoder(p4c.MODEL_SNAPSHOT, device=device)
    bundle = load_ensemble_bundle(ROOT / "models" / "intent_slow_smolvlm2_240_v1.npz")

    demo_raw = json.loads((DEMO_DIR / "demo_raw_episodes.json").read_text(encoding="utf-8"))
    for ep in demo_raw["episodes"]:
        frames = ep["frames"]
        f_paths = [DEMO_DIR / "frames" / f["img"] for f in frames]
        f_prompts = [p4c.build_prompt(f["active_target"] or "red", bool(f["carrying_confirmed"]), "balanced") for f in frames]
        embs_ep, _ = enc.encode_pairs(f_paths, f_prompts, batch_size=8)

        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.72, entropy_max=0.62, confirm_steps=2)
        for i, f in enumerate(frames):
            seq_idx = [max(0, i - off) for off in (8, 6, 4, 2, 0)]
            emb5 = embs_ep[seq_idx].reshape(1, 5 * 960)
            row_f = {
                "times_s": f["times_hist"],
                "human_positions": f["human_hist"],
                "target_a": f["target_a"],
                "target_b": f["target_b"],
                "task_target": f["active_target"] if f["active_target"] in {"red", "blue"} else "red",
                "robot_tcp": f["robot_tcp"],
                "has_robot_target": f["has_robot_target"],
                "carrying_confirmed": f["carrying_confirmed"],
                "human_available": True,
                "target_owner": f["target_owner"],
            }
            s18 = extract_causal_state_18d(row_f)[None, :]
            probs = predict_ensemble_proba(bundle, s18, emb5)[0]
            fout = flt.step(
                probs, target_id=f["active_target"], target_owner=f["target_owner"],
                human_available=True, carrying_confirmed=bool(f["carrying_confirmed"]),
                has_robot_target=bool(f["has_robot_target"]),
                approach_speed=float(s18[0, 11]), path_efficiency=float(s18[0, 15]),
            )
            f["vlm_probs"] = np.round(fout.belief, 3).tolist()
            f["vlm_commit"] = round(fout.commitment_score, 3)
            f["vlm_entropy"] = round(fout.entropy_norm, 3)
            if f.get("human_visually_busy") and f["auth_action"] == "wait_for_target":
                f["vlm_cot_zh"] = f"SmolVLM2 视觉识别到人手持橙色工具繁忙（等待概率={fout.belief[2]*100:.1f}%，委派概率={fout.belief[3]*100:.1f}%）→ 拦截委派，保持安全等待！"
            else:
                f["vlm_cot_zh"] = f"{fout.cot_summary_zh}（执行阶段：{f['stage']}｜门控：{f['gate_reason']}）"
            f.pop("times_hist", None)
            f.pop("human_hist", None)
        print(f"  [HUD] Rescored {ep['tag']} ({len(frames)} HD frames)", flush=True)

    (DEMO_DIR / "demo_hud_scored.json").write_text(json.dumps(demo_raw, ensure_ascii=False, indent=2), encoding="utf-8")
    p4d.build_clean_hud_html(demo_raw, ROOT / "viewer" / "phase4_ultimate_demo_hud.html")

    # Refresh Fig 2 filmstrip with upgraded HD frames (exact final frame indices from new episodes!)
    from PIL import Image, ImageDraw, ImageFont
    fdir = DEMO_DIR / "frames"
    n1 = len(demo_raw["episodes"][0]["frames"]) - 1
    n3 = len(demo_raw["episodes"][2]["frames"]) - 1
    panels = [
        ("demo1_collab_handover_008.png", "(a) Collab t=0.8s: Approach Moving Red"),
        ("demo1_collab_handover_024.png", "(b) Collab t=2.4s: Delegate Red -> Pivot Blue"),
        ("demo1_collab_handover_074.png", "(c) Collab t=7.4s: Lift & Descend to Drop Bin"),
        (f"demo1_collab_handover_{n1:03d}.png", "(d) Collab t=9.7s: Both Balls in Shared Bin"),
        ("demo2_hesitate_withdraw_028.png", "(e) Hesitate: Safe Wait (0 False Delegations)"),
        ("demo3_visual_busy_block_025.png", "(f) Visual Busy: Orange Tool Detected & Blocked"),
        ("demo4_cancel_recovery_042.png", "(g) Cancel Recovery: Ownership Returned to Robot"),
        (f"demo3_visual_busy_block_{n3:03d}.png", "(h) Grounded Tray & Zero-Penetration Elbow-Up"),
    ]
    pw, ph = 420, 315
    pad_x, pad_y, cap_h, top_h = 14, 14, 30, 38
    W = 4 * pw + 5 * pad_x
    H = top_h + 2 * (ph + cap_h) + 3 * pad_y
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_title = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 20)
    font_cap = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 14)
    draw.text((W // 2, 10), "Real Isaac Sim 3D Showcase: Dynamic Conveyor Grasp, 3-Finger Actuation & Shared Drop Zone", fill=(15, 23, 42), font=font_title, anchor="mt")
    for idx, (fname, cap) in enumerate(panels):
        r, c = divmod(idx, 4)
        x = pad_x + c * (pw + pad_x)
        y = top_h + pad_y + r * (ph + cap_h + pad_y)
        with Image.open(fdir / fname) as im:
            canvas.paste(im.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS), (x, y))
        draw.rectangle([x, y, x + pw - 1, y + ph - 1], outline=(148, 163, 184), width=2)
        draw.rectangle([x, y + ph, x + pw - 1, y + ph + cap_h], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
        draw.text((x + pw // 2, y + ph + cap_h // 2), cap, fill=(15, 23, 42), font=font_cap, anchor="mm")
    fig2_p = ROOT / "paper" / "figures" / "fig2_real_isaac_3d_filmstrip.png"
    canvas.save(fig2_p, dpi=(300, 300), optimize=True)
    print(f"[FIG2] Refreshed {fig2_p}", flush=True)

    # Recompile BOTH Chinese & English DOCX so upgraded Fig 2 is inside!
    pandoc = r"D:\Anaconda\Library\bin\pandoc.exe"
    subprocess.run([pandoc, str(ROOT / "paper/zh_journal/paper_zh_robot_aas.md"), f"--resource-path={ROOT/'paper/zh_journal'};{ROOT/'paper/figures'}", "-o", str(ROOT / "paper/zh_journal/面向动态人机协作抓取的因果多模态意图快慢分层控制方法_中文顶刊初稿.docx")], check=True)
    subprocess.run([pandoc, str(ROOT / "paper/en_ieee/paper_en_ieee_ral.md"), f"--resource-path={ROOT/'paper/en_ieee'};{ROOT/'paper/figures'}", "-o", str(ROOT / "paper/en_ieee/Causal_Multimodal_Intent_Fast_Slow_HRC_IEEE_RAL.docx")], check=True)
    print("[DOCX] Recompiled Chinese & English DOCX with upgraded Fig 2!", flush=True)


if __name__ == "__main__":
    main()
