r"""Compose Publication-Grade Chinese Telemetry HUD + Real Isaac Sim 6.0.1 RTX Frames into H.264 MP4s!

Reads `D:\jaka_vla_paper\demos\isaac_6scenarios_showcase\raw\*` and outputs:
  - 6 individual scenario MP4s (`01_fast_only_compete.mp4` .. `06_tool_busy_and_prohibit.mp4`)
  - 1 complete stitched highlight reel (`00_FULL_HRC_6Scenarios_Showcase.mp4`) with Chinese title cards
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\jaka_vla_paper")
BASE_DIR = ROOT / "demos" / "isaac_6scenarios_showcase"
RAW_DIR = BASE_DIR / "raw"
OUT_DIR = BASE_DIR / "videos"

W_SIM, H_SIM = 720, 540
W_HUD = 480
W_TOT, H_TOT = W_SIM + W_HUD, H_SIM  # 1200 x 540 (divisible by 16 for H.264!)
FPS = 15

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]
FONT_REG_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    cands = FONT_CANDIDATES if bold else FONT_REG_CANDIDATES
    for fp in cands:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


F_TITLE = load_font(26, bold=True)
F_SUB = load_font(16, bold=False)
F_H2 = load_font(15, bold=True)
F_TXT = load_font(13, bold=False)
F_TXT_B = load_font(13, bold=True)
F_SM = load_font(11, bold=False)

LABEL_ZH = [
    ("继续机械臂抓取 (continue)", (56, 189, 248)),
    ("夹持搬运投放 (carry)", (168, 85, 247)),
    ("保守等待观察 (wait)", (245, 158, 11)),
    ("主动委派人工 (delegate)", (34, 197, 94)),
]


def make_title_card(title: str, subtitle: str, idx: int, total: int) -> np.ndarray:
    img = Image.new("RGB", (W_TOT, H_TOT), (11, 17, 32))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([80, 120, W_TOT - 80, H_TOT - 120], radius=18, fill=(17, 24, 39), outline=(56, 189, 248), width=2)
    d.text((120, 155), f"ISAAC SIM 6.0.1 开启重力纯 PD 动力学实测 · 第 {idx}/{total} 幕", fill=(56, 189, 248), font=F_H2)
    d.text((120, 205), title, fill=(248, 250, 252), font=F_TITLE)
    d.text((120, 270), subtitle, fill=(203, 213, 225), font=F_SUB)
    d.text((120, 355), "左侧：真实 NVIDIA Isaac Sim 6.0.1 60 Hz PhysX 3D 渲染   |   右侧：30 Hz 实时语义概率、RSAS 权限与安全净空监控", fill=(148, 163, 184), font=F_TXT)
    return np.asarray(img, dtype=np.uint8)


def compose_frame(sim_img: Image.Image, sc_title: str, sc_sub: str, f: dict[str, Any]) -> np.ndarray:
    canvas = Image.new("RGB", (W_TOT, H_TOT), (11, 17, 32))
    if sim_img.size != (W_SIM, H_SIM):
        sim_img = sim_img.resize((W_SIM, H_SIM), Image.Resampling.BILINEAR)
    canvas.paste(sim_img, (0, 0))
    d = ImageDraw.Draw(canvas)

    # Top overlay banner on Isaac Sim viewport
    d.rectangle([0, 0, W_SIM, 56], fill=(10, 15, 28))
    d.text((14, 7), sc_title, fill=(248, 250, 252), font=F_H2)
    d.text((14, 30), sc_sub, fill=(148, 163, 184), font=F_SM)

    # Bottom timestamp badge on viewport
    d.rounded_rectangle([12, H_SIM - 34, 240, H_SIM - 8], radius=6, fill=(15, 23, 42), outline=(51, 65, 85))
    d.text((22, H_SIM - 29), f"t = {f['t']:5.2f} s  |  PhysX 60Hz 纯PD", fill=(226, 232, 240), font=F_SM)

    # Right-side HUD Panel
    x0 = W_SIM + 12
    x1 = W_TOT - 12

    # Card 1: Safety & PhysX Pure-PD
    d.rounded_rectangle([x0, 10, x1, 148], radius=10, fill=(17, 24, 39), outline=(51, 65, 85))
    d.text((x0 + 12, 18), "PhysX 物理安全与快系统监控", fill=(56, 189, 248), font=F_H2)
    if f["retreat"]:
        d.rounded_rectangle([x1 - 148, 16, x1 - 10, 38], radius=9, fill=(153, 27, 27))
        d.text((x1 - 138, 20), "主动外撤 Active Retreat", fill=(254, 202, 202), font=F_SM)
    else:
        d.rounded_rectangle([x1 - 102, 16, x1 - 10, 38], radius=9, fill=(22, 101, 52))
        d.text((x1 - 92, 20), "安全追踪 0 碰撞", fill=(187, 247, 208), font=F_SM)

    clr = f["h_clr"]
    clr_col = (239, 68, 68) if clr < 0.08 else ((245, 158, 11) if clr < 0.205 else (74, 222, 128))
    d.text((x0 + 12, 48), f"人机净空: {clr:.3f} m", fill=clr_col, font=F_TXT_B)
    d.text((x0 + 190, 48), f"PD 误差: {f['pd_err_rad']:.4f} rad ({f['pd_err_mm']:.1f} mm)", fill=(226, 232, 240), font=F_TXT)
    d.text((x0 + 12, 72), f"末端 Jerk: {f['jerk']:.1f} m/s³", fill=(203, 213, 225), font=F_TXT)
    d.text((x0 + 190, 72), f"已完成: 机 {f['robot_done']} / 人 {f['human_done']}  |  碰撞: {f['collisions']}", fill=(203, 213, 225), font=F_TXT)

    # Clearance bar
    d.text((x0 + 12, 100), f"净空安全条 (0.08m 静态门限 / 0.205m 外撤)   [{f['shield_tag']}]", fill=(148, 163, 184), font=F_SM)
    bx0, bx1, by0, by1 = x0 + 12, x1 - 12, 120, 134
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=4, fill=(30, 41, 59))
    frac = max(0.0, min(1.0, clr / 0.40))
    d.rounded_rectangle([bx0, by0, int(bx0 + (bx1 - bx0) * frac), by1], radius=4, fill=clr_col)

    # Card 2: Slow System 4-Class Probabilities
    d.rounded_rectangle([x0, 158, x1, 294], radius=10, fill=(17, 24, 39), outline=(51, 65, 85))
    d.text((x0 + 12, 166), "慢系统 4 分类语义概率", fill=(56, 189, 248), font=F_H2)
    d.text((x1 - 140, 168), f"C={f['conf']:.2f}   H={f['ent']:.2f}", fill=(148, 163, 184), font=F_SM)
    probs = f["probs"]
    for i, (lb, col) in enumerate(LABEL_ZH):
        y = 192 + i * 24
        p = float(probs[i]) if i < len(probs) else 0.0
        d.text((x0 + 12, y), lb, fill=(226, 232, 240), font=F_SM)
        d.text((x1 - 52, y), f"{p*100:5.1f}%", fill=(226, 232, 240), font=F_SM)
        pbx0, pbx1 = x0 + 172, x1 - 60
        d.rounded_rectangle([pbx0, y + 3, pbx1, y + 13], radius=3, fill=(30, 41, 59))
        if p > 0.005:
            d.rounded_rectangle([pbx0, y + 3, int(pbx0 + (pbx1 - pbx0) * min(1.0, p)), y + 13], radius=3, fill=col)

    # Card 3: RSAS Bridge
    d.rounded_rectangle([x0, 304, x1, 416], radius=10, fill=(17, 24, 39), outline=(51, 65, 85))
    d.text((x0 + 12, 312), "RSAS 运行时语义权限桥接层", fill=(56, 189, 248), font=F_H2)
    dir_txt = f"禁止委派 v{f['dir_ver']}" if f["prohibit"] else f"允许委派 v{f['dir_ver']}"
    dir_bg = (153, 27, 27) if f["prohibit"] else (30, 64, 175)
    d.rounded_rectangle([x1 - 102, 310, x1 - 10, 330], radius=8, fill=dir_bg)
    d.text((x1 - 92, 313), dir_txt, fill=(248, 250, 252), font=F_SM)

    d.text((x0 + 12, 338), f"最终授权: {f['auth_act']}  (streak {f['streak']}/2)", fill=(248, 250, 252), font=F_TXT_B)
    d.text((x0 + 12, 359), f"裁决依据: {f['auth_reason']}  |  人手: {'空手可用' if f['human_available'] else '手持橙色工具忙碌'}", fill=(251, 191, 36) if not f["human_available"] else (148, 163, 184), font=F_SM)
    d.text((x0 + 12, 378), f"红球状态: {f['red']}", fill=(248, 113, 113), font=F_SM)
    d.text((x0 + 12, 395), f"蓝球状态: {f['blue']}", fill=(96, 165, 250), font=F_SM)

    # Card 4: Live Event Log
    d.rounded_rectangle([x0, 426, x1, H_TOT - 10], radius=10, fill=(17, 24, 39), outline=(51, 65, 85))
    d.text((x0 + 12, 434), "实时裁决与协同事件流", fill=(56, 189, 248), font=F_H2)
    lv_cols = {"info": (203, 213, 225), "good": (74, 222, 128), "warn": (251, 191, 36), "danger": (248, 113, 113)}
    for j, ev in enumerate(f["events"][:4]):
        d.text((x0 + 12, 456 + j * 17), f"[{ev['t']:4.1f}s] {ev['msg']}", fill=lv_cols.get(ev["lv"], (203, 213, 225)), font=F_SM)

    return np.asarray(canvas, dtype=np.uint8)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
    scenarios = manifest["scenarios"]

    full_path = OUT_DIR / "00_FULL_HRC_6Scenarios_Showcase.mp4"
    full_writer = imageio.get_writer(str(full_path), fps=FPS, codec="libx264", quality=8, macro_block_size=None)

    for idx, sc_info in enumerate(scenarios, start=1):
        sc_id = sc_info["id"]
        sc_dir = RAW_DIR / sc_id
        tele = json.loads((sc_dir / "telemetry.json").read_text(encoding="utf-8"))
        out_mp4 = OUT_DIR / f"{sc_id}.mp4"
        writer = imageio.get_writer(str(out_mp4), fps=FPS, codec="libx264", quality=8, macro_block_size=None)

        card = make_title_card(tele["title"], tele["subtitle"], idx, len(scenarios))
        for _ in range(int(FPS * 1.4)):
            full_writer.append_data(card)

        for f in tele["frames"]:
            sim_img = Image.open(sc_dir / f["file"]).convert("RGB")
            comp = compose_frame(sim_img, tele["title"], tele["subtitle"], f)
            writer.append_data(comp)
            full_writer.append_data(comp)
        writer.close()
        print(f"[VIDEO] Exported {out_mp4.name} ({len(tele['frames'])} frames)", flush=True)

    full_writer.close()
    print(f"[VIDEO] Exported FULL REEL -> {full_path} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
