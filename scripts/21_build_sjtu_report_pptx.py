# -*- coding: utf-8 -*-
"""
Build the updated SJTU Advisor Report PPTX based directly on the user's
uploaded SJTU official template, preserving all native SJTU visual assets
(gate cover, crest, calligraphy, crimson section dividers, content layout,
and thank-you slide) while updating all content to the finalized project
and paper with rich simulation renders, architecture diagrams, and charts.
"""

import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

TEMPLATE_PATH = (
    r"C:\Users\GPX\.gemini\antigravity\brain\53c51d09-8da4-4a75-b8aa-a095e63c070c"
    r"\.user_uploaded\media_1797933597935_96b333dc.pptx"
)
OUTPUT_PATH = (
    r"D:\jaka_vla_paper\paper\zh_journal"
    r"\面向传送带人机协作分拣的快慢协同控制_导师汇报PPT_新版.pptx"
)

FIG_DIR = r"D:\jaka_vla_paper\paper\figures"
IMG_WORKSTATION = os.path.join(FIG_DIR, "fig_story1_workstation_4frames.png")
IMG_ARCH = os.path.join(FIG_DIR, "fig_embodied2_net_arch.png")
IMG_MAIN_RES = os.path.join(FIG_DIR, "fig_embodied3_main_results.png")
IMG_VLM_COMOV = os.path.join(FIG_DIR, "fig_r2_4_vlm_disentangle_and_comoving.png")
IMG_RSAS = os.path.join(FIG_DIR, "fig_r2_3_rsas_fsm_and_tiers.png")
IMG_FAST_E1 = os.path.join(FIG_DIR, "fig_r2_5_e1_120eps_full.png")
IMG_PURE_PD = os.path.join(FIG_DIR, "fig9_pure_pd_physx_12scenarios.png")

IMG_TEST_TOOL = (
    r"D:\jaka_vla_paper\experiments\phase11_unified_smolvlm_closedloop"
    r"\dataset\test_imgs\test_000_wait_for_target.jpg"
)
IMG_TEST_DIST = (
    r"D:\jaka_vla_paper\experiments\phase11_unified_smolvlm_closedloop"
    r"\dataset\test_imgs\test_012_delegate_to_human.jpg"
)
IMG_ROI_TOOL = (
    r"D:\jaka_vla_paper\experiments\phase12_round2_rigor\roi_samples\roi_test_00.jpg"
)
IMG_ROI_DIST = (
    r"D:\jaka_vla_paper\experiments\phase12_round2_rigor\roi_samples\roi_test_12.jpg"
)

# SJTU Brand Palette
SJTU_RED = RGBColor(0x9A, 0x16, 0x1D)
SJTU_DARK = RGBColor(0x78, 0x12, 0x18)
INK_DARK = RGBColor(0x18, 0x18, 0x18)
INK_BODY = RGBColor(0x2D, 0x2D, 0x2D)
INK_MUTED = RGBColor(0x5A, 0x5A, 0x5A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

BLUE_ACCENT = RGBColor(0x1D, 0x4E, 0x89)
TEAL_ACCENT = RGBColor(0x15, 0x6B, 0x5B)
AMBER_ACCENT = RGBColor(0xB4, 0x53, 0x09)
SLATE_ACCENT = RGBColor(0x33, 0x41, 0x55)

BG_ROSE = RGBColor(0xFB, 0xF4, 0xF4)
BG_BLUE = RGBColor(0xF2, 0xF7, 0xFC)
BG_TEAL = RGBColor(0xF1, 0xFA, 0xF7)
BG_AMBER = RGBColor(0xFF, 0xF8, 0xEE)
BG_GRAY = RGBColor(0xF6, 0xF7, 0xF9)
BORDER_LIGHT = RGBColor(0xDC, 0xD4, 0xD4)

FONT_ZH = "微软雅黑"


def set_run_font(run, size_pt, bold=False, color=INK_BODY, font_name=FONT_ZH):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag))
            rPr.append(el)
        el.set("typeface", font_name)


def replace_textbox_text(shape, new_text, size_pt=None, bold=None, color=None, align=None):
    tf = shape.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    if align is not None:
        p.alignment = align
    # Preserve existing first run style if not overridden
    orig_size, orig_bold, orig_color, orig_font = None, None, None, FONT_ZH
    if p.runs:
        r0 = p.runs[0]
        orig_size = r0.font.size
        orig_bold = r0.font.bold
        if r0.font.color and r0.font.color.type == 1:
            orig_color = r0.font.color.rgb
        if r0.font.name:
            orig_font = r0.font.name
    # Clear extra paragraphs
    for extra_p in list(tf.paragraphs)[1:]:
        extra_p._p.getparent().remove(extra_p._p)
    p.text = ""
    run = p.add_run()
    run.text = new_text
    run.font.name = orig_font or FONT_ZH
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    elif orig_size is not None:
        run.font.size = orig_size
    if bold is not None:
        run.font.bold = bold
    elif orig_bold is not None:
        run.font.bold = orig_bold
    if color is not None:
        run.font.color.rgb = color
    elif orig_color is not None:
        run.font.color.rgb = orig_color


def delete_slide(prs, slide_idx):
    sldIdLst = prs.slides._sldIdLst
    sldId = list(sldIdLst)[slide_idx]
    rId = sldId.rId
    prs.part.drop_rel(rId)
    sldIdLst.remove(sldId)


def add_content_slide(prs, title_text, tag_text=None):
    """Create a slide using the native SJTU Layout 19 (Vertical Title and Text)."""
    slide = prs.slides.add_slide(prs.slide_layouts[19])
    # Populate the native title placeholder (idx=11)
    title_ph = None
    for ph in slide.placeholders:
        if ph.placeholder_format.idx == 11:
            title_ph = ph
            break
    if title_ph is not None:
        title_ph.left = Inches(0.68)
        title_ph.top = Inches(0.28)
        title_ph.width = Inches(9.65)
        title_ph.height = Inches(0.62)
        tf = title_ph.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.text = ""
        r = p.add_run()
        r.text = title_text
        set_run_font(r, 23, bold=True, color=INK_DARK)
    if tag_text:
        pill = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(9.10), Inches(7.08), Inches(3.85), Inches(0.30),
        )
        pill.fill.solid()
        pill.fill.fore_color.rgb = BG_ROSE
        pill.line.color.rgb = SJTU_RED
        pill.line.width = Pt(0.75)
        tf = pill.text_frame
        tf.margin_left = Inches(0.08)
        tf.margin_right = Inches(0.08)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = tag_text
        set_run_font(r, 10, bold=True, color=SJTU_DARK)
    return slide


def add_picture_fit(slide, img_path, left, top, max_w, max_h, border=True):
    """Insert image preserving aspect ratio, centered inside (left, top, max_w, max_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio >= box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    if border:
        bg = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(x - 0.03), Inches(y - 0.03),
            Inches(w + 0.06), Inches(h + 0.06),
        )
        bg.fill.solid()
        bg.fill.fore_color.rgb = WHITE
        bg.line.color.rgb = BORDER_LIGHT
        bg.line.width = Pt(1.0)
    pic = slide.shapes.add_picture(
        img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h)
    )
    return pic, (x, y, w, h)


def add_card(
    slide, left, top, width, height, title, bullets,
    accent=SJTU_RED, fill=WHITE, title_size=13.5, body_size=11.5,
    header_bar=True,
):
    """Add a clean SJTU-styled rounded card with left/top accent and concise text."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    card.line.color.rgb = accent
    card.line.width = Pt(1.25)

    if header_bar:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(left + 0.14), Inches(top + 0.12),
            Inches(0.07), Inches(0.24),
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + (0.28 if header_bar else 0.14)),
        Inches(top + 0.08),
        Inches(width - (0.40 if header_bar else 0.28)),
        Inches(height - 0.14),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4)
    r0 = p0.add_run()
    r0.text = title
    set_run_font(r0, title_size, bold=True, color=accent)

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(3)
        p.line_spacing = 1.15
        if isinstance(b, tuple):
            lead, rest = b
            r1 = p.add_run()
            r1.text = lead
            set_run_font(r1, body_size, bold=True, color=INK_DARK)
            r2 = p.add_run()
            r2.text = rest
            set_run_font(r2, body_size, bold=False, color=INK_BODY)
        else:
            r = p.add_run()
            r.text = b
            set_run_font(r, body_size, bold=False, color=INK_BODY)
    return card


def add_caption_strip(slide, left, top, width, height, text, fill=BG_ROSE, accent=SJTU_DARK, size=11.0, bold=False):
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = accent
    box.line.width = Pt(1.0)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.line_spacing = 1.12
    r = p.add_run()
    r.text = text
    set_run_font(r, size, bold=bold, color=INK_DARK)
    return box


def add_section_title_text(slide, title_text, subtitle_text):
    """Replace nested native section title inside '组合 3 -> 组合 4 -> 矩形 7' and add clean subtitle."""
    # Remove any old extra top-level textboxes on divider
    for sh in list(slide.shapes):
        if sh.shape_type == 17:  # TEXT_BOX
            sh._element.getparent().remove(sh._element)

    def walk_replace(container):
        for sh in container.shapes:
            if sh.shape_type == 6:  # GROUP
                walk_replace(sh)
            elif sh.name == "矩形 7" and sh.has_text_frame:
                replace_textbox_text(
                    sh, title_text, size_pt=34, bold=True, color=WHITE, align=PP_ALIGN.LEFT
                )

    walk_replace(slide)

    # Clean subtitle positioned below the thin white line, well left of the giant section digit
    tb = slide.shapes.add_textbox(Inches(1.88), Inches(4.85), Inches(6.20), Inches(1.10))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.line_spacing = 1.25
    r = p.add_run()
    r.text = subtitle_text
    set_run_font(r, 15.5, bold=False, color=RGBColor(0xF8, 0xE6, 0xE6))


def reorder_slides(prs, new_order_indices):
    """Reorder slides according to a list of 0-based indices into current prs.slides."""
    sldIdLst = prs.slides._sldIdLst
    items = list(sldIdLst)
    for it in items:
        sldIdLst.remove(it)
    for idx in new_order_indices:
        sldIdLst.append(items[idx])


def main():
    prs = Presentation(TEMPLATE_PATH)

    # ------------------------------------------------------------------
    # 1. Edit kept native SJTU template slides BEFORE deleting old ones
    # Kept indices (0-based):
    #   0: Cover
    #   1: TOC
    #   2: Section 1 Divider ("1")
    #   6: Section 2 Divider ("2")
    #   9: Section 3 Divider ("3")
    #   15: Thank You
    # ------------------------------------------------------------------

    # Slide 1 (Cover)
    s_cover = prs.slides[0]
    for sh in s_cover.shapes:
        if not sh.has_text_frame:
            continue
        t = sh.text_frame.text.strip()
        if "VLA-CoT" in t:
            sh.top = Inches(4.42)
            sh.height = Inches(0.65)
            replace_textbox_text(
                sh,
                "面向传送带人机协作分拣的意图感知快慢协同控制",
                size_pt=26, bold=True, color=SJTU_RED, align=PP_ALIGN.CENTER,
            )
        elif "汇报人" in t:
            replace_textbox_text(sh, "汇报人：高培鑫", size_pt=16, bold=False, color=SJTU_RED)
        elif "日期" in t:
            replace_textbox_text(sh, "日期：2026-12-22", size_pt=16, bold=False, color=SJTU_RED)

    # Add crisp subtitle on Cover
    sub_tb = s_cover.shapes.add_textbox(Inches(1.50), Inches(5.15), Inches(10.33), Inches(0.45))
    tf_sub = sub_tb.text_frame
    p_sub = tf_sub.paragraphs[0]
    p_sub.alignment = PP_ALIGN.CENTER
    r_sub = p_sub.add_run()
    r_sub.text = "项目迭代进展 · 仿真闭环验证 · SCI 论文定稿汇报"
    set_run_font(r_sub, 15, bold=False, color=INK_MUTED)

    # Slide 2 (TOC)
    s_toc = prs.slides[1]
    toc_map = {
        "研究任务与增量目标": "研究背景与仿真工位升级",
        "已完成工作与技术细节": "三模块快慢协同技术方案",
        "近期进展与后续路线": "仿真闭环验证与后续规划",
    }
    for sh in s_toc.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t in toc_map:
                replace_textbox_text(sh, toc_map[t], size_pt=21, bold=True, color=SJTU_RED)

    # Section Dividers (indices 2, 6, 9)
    add_section_title_text(
        prs.slides[2],
        "研究背景与工位升级",
        "从“被动避障”走向“意图感知协同”\n从刚性圆柱走向拟人手防过拟合仿真",
    )
    add_section_title_text(
        prs.slides[6],
        "快慢协同技术方案",
        "慢系统 (~2 Hz 轨迹 + SmolVLM2)  ·  RSAS 权限层 (30 Hz)\n快系统 (30 Hz 前视 IK + 残差 PPO + 预测安全盾)",
    )
    add_section_title_text(
        prs.slides[9],
        "实验验证与后续规划",
        "1,080 局统一闭环评测  ·  12 场景纯 PD 动力学实测\n实时交互演示与实体 JAKA ZU7 真机落地路线",
    )

    # Thank You Slide (index 15)
    s_end = prs.slides[15]
    for sh in s_end.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if "VLA-CoT" in t:
                sh.left = Inches(2.50)
                sh.width = Inches(8.33)
                replace_textbox_text(
                    sh,
                    "面向传送带人机协作分拣的意图感知快慢协同控制  |  请各位老师批评指正",
                    size_pt=15, bold=False, color=INK_MUTED, align=PP_ALIGN.CENTER,
                )

    # NOTE: Add all 9 new slides BEFORE deleting obsolete slides so python-pptx
    # allocates fresh slide17.xml..slide25.xml with ZERO ZIP partname collisions!

    # ------------------------------------------------------------------
    # 2. Build 9 new, visually rich content slides (Layout 19)
    # ------------------------------------------------------------------

    # [C0 -> Final S04] 1.1 研究痛点与项目迭代演进
    c0 = add_content_slide(prs, "1.1  研究痛点与项目迭代演进", "Section 1 · 背景与升级")
    add_card(
        c0, 0.55, 1.15, 3.92, 1.58,
        "痛点 1 · 仅躲不让引发争抢",
        [
            "传统避障仅将人手视为动态障碍物；",
            "人手伸向同一移动目标时，机械臂反复退让又回扑，引发高频硬干预与抖动。",
        ],
        accent=SJTU_RED, fill=BG_ROSE, title_size=13, body_size=11,
    )
    add_card(
        c0, 4.70, 1.15, 3.92, 1.58,
        "痛点 2 · 仅凭坐标分不清语义",
        [
            "人手经过传送带可能是“空手接管”，也可能是“手持工具路过”或“口头禁止委派”；",
            "缺乏视觉与指令上下文极易发生误委派。",
        ],
        accent=BLUE_ACCENT, fill=BG_BLUE, title_size=13, body_size=11,
    )
    add_card(
        c0, 8.85, 1.15, 3.92, 1.58,
        "痛点 3 · 跨频异步竞态冲突",
        [
            "VLM 单帧推理需 146–222 ms (~2 Hz)，底层安全控制需 30 Hz 实时闭环；",
            "迟到旧指令直接下发会导致跨目标越权争抢。",
        ],
        accent=TEAL_ACCENT, fill=BG_TEAL, title_size=13, body_size=11,
    )
    add_picture_fit(c0, IMG_WORKSTATION, 0.55, 2.86, 12.22, 3.40, border=True)
    add_caption_strip(
        c0, 0.55, 6.36, 12.22, 0.62,
        "版本演进对比：7 月初版（刚性黄色圆柱手 + 规则 CoT 占位 + 短训 PPO）  ➔  当前终版（多关节拟人前臂手掌 + 实时 SmolVLM2 视觉语义头 + 形式化验证 RSAS 权限层 + 完整残差 PPO + 12 场景开启重力纯 PD 物理闭环）",
        fill=BG_GRAY, accent=SLATE_ACCENT, size=10.5, bold=True,
    )

    # [C1 -> Final S05] 1.2 仿真工位升级：拟人手建模与防过拟合视觉设计
    c1 = add_content_slide(prs, "1.2  仿真工位升级：拟人手建模与防过拟合视觉设计", "Section 1 · 仿真场景")
    quad = [
        (IMG_TEST_TOOL, "① 全图：手持未见绿色卡尺", "人手握持训练未见工具经过 → 应抑制委派", SJTU_RED),
        (IMG_ROI_TOOL, "② 手部中心 ROI 放大裁剪", "160×160 → 384×384 聚焦手部与工具细节", SJTU_DARK),
        (IMG_TEST_DIST, "③ 全图：空手 + 桌面卡尺干扰", "同类卡尺摆放在桌面，人手空手伸向目标 → 允许委派", TEAL_ACCENT),
        (IMG_ROI_DIST, "④ 手部中心 ROI 放大裁剪", "滤除桌面同类物体干扰，防止背景颜色捷径过拟合", BLUE_ACCENT),
    ]
    w_box = 2.92
    gap = 0.18
    x0 = 0.55
    for idx, (img_p, cap_t, cap_s, col) in enumerate(quad):
        xi = x0 + idx * (w_box + gap)
        add_picture_fit(c1, img_p, xi, 1.22, w_box, 2.92, border=True)
        add_card(
            c1, xi, 4.24, w_box, 1.25,
            cap_t, [cap_s],
            accent=col, fill=WHITE, title_size=12, body_size=10.5, header_bar=False,
        )
    add_caption_strip(
        c1, 0.55, 5.66, 12.22, 1.24,
        "核心设计意图与客观边界：\n"
        "•  拟人化建模：放弃旧版刚性黄色圆柱，在 Isaac Sim 6.0.1 中构建多关节前臂与五指手掌模型，提升人手语义辨识度。\n"
        "•  防过拟合对照评测：刻意设计“未见绿色卡尺（手持 vs 桌面干扰）”40 帧留出集，检验模型是否真正聚焦手部区域而非死记颜色特征。\n"
        "•  诚实边界说明：当前手部 ROI 裁剪框由仿真三维位置投影辅助定位，后续真机阶段将替换为独立视觉手部检测器。",
        fill=BG_ROSE, accent=SJTU_RED, size=11, bold=False,
    )

    # [C2 -> Final S07] 2.1 系统总体架构与网络算法原理
    c2 = add_content_slide(prs, "2.1  系统总体架构与网络算法原理", "Section 2 · 总体架构")
    add_picture_fit(c2, IMG_ARCH, 0.45, 1.08, 12.43, 4.78, border=True)
    add_card(
        c2, 0.45, 5.95, 4.02, 1.04,
        "慢系统 · ~2 Hz 异步语义推理",
        ["17 维移动参考系轨迹网 + 冻结 SmolVLM2-500M 视觉头，输出概率修正后的高层协作建议。"],
        accent=BLUE_ACCENT, fill=BG_BLUE, title_size=12, body_size=10.2,
    )
    add_card(
        c2, 4.65, 5.95, 4.02, 1.04,
        "RSAS 权限层 · 30 Hz 安全裁决",
        ["十阶段状态机 + 代次编号 + 指令版本门控，将慢系统建议转化为无竞态的执行授权。"],
        accent=AMBER_ACCENT, fill=BG_AMBER, title_size=12, body_size=10.2,
    )
    add_card(
        c2, 8.85, 5.95, 4.02, 1.04,
        "快系统 · 30 Hz 独立实时控制",
        ["0.35 s 前视 IK + ±0.015 m 有界残差 PPO + 0.85 s 预测外撤安全盾，永不被 VLM 阻塞。"],
        accent=TEAL_ACCENT, fill=BG_TEAL, title_size=12, body_size=10.2,
    )

    # [C3 -> Final S08] 2.2 慢系统：移动参考系轨迹 + SmolVLM2 视觉修正
    c3 = add_content_slide(prs, "2.2  慢系统：移动参考系轨迹 + SmolVLM2 视觉修正", "Section 2 · 慢系统")
    add_card(
        c3, 0.50, 1.15, 4.35, 1.72,
        "1. 去特权移动目标参考系轨迹分支",
        [
            ("17 维可观测特征：", "以移动目标为原点构建相对位置/速度，彻底移除仿真特权特征 human_available。"),
            ("轻量化集成：", "5 种子 MLP (LN→17→32→4) + 温度校准，单步仅 0.4 ms。"),
        ],
        accent=BLUE_ACCENT, fill=BG_BLUE, title_size=12.5, body_size=10.5,
    )
    add_card(
        c3, 0.50, 3.00, 4.35, 1.80,
        "2. 冻结 SmolVLM2-500M 视觉语言头",
        [
            ("低开销微调：", "冻结主干提取手部 ROI + 文本特征，仅训练 960→64→1 分类头（RTX 5070 实测 146–222 ms）。"),
            ("概率修正融合：", "P_fused(delegate) = P_kin(delegate) × p_vlm，精准拦截手持工具与口头禁委派。"),
        ],
        accent=SJTU_RED, fill=BG_ROSE, title_size=12.5, body_size=10.5,
    )
    add_card(
        c3, 0.50, 4.93, 4.35, 1.98,
        "3. 40 帧留出评测与诚实定位",
        [
            ("消融跃升：", "仅轨迹 50% → +文本 70% → +全图视觉 80% → +ROI 多模态 85%（vs 文本 p=0.03125）。"),
            ("ROI 净增益：", "纯视觉 F1 由 0.759 升至 0.800，桌面干扰 12/12 全对；未见工具 6/12，待扩充样本。"),
        ],
        accent=TEAL_ACCENT, fill=BG_TEAL, title_size=12.5, body_size=10.5,
    )
    add_picture_fit(c3, IMG_VLM_COMOV, 5.02, 1.15, 7.80, 4.65, border=True)
    add_caption_strip(
        c3, 5.02, 5.92, 7.80, 0.99,
        "右图解读：左子图展示 V0–V3-ROI 在未见绿色卡尺与桌面干扰留出集上的 5 档消融；右子图展示 3 档传送带速度（0.025 / 0.045 / 0.070 m/s）下移动目标参考系对比世界坐标参考系的跨带速鲁棒性趋势。",
        fill=BG_GRAY, accent=SLATE_ACCENT, size=10.5,
    )

    # [C4 -> Final S09] 2.3 权限层 RSAS：异步竞态拦截与形式化检验
    c4 = add_content_slide(prs, "2.3  权限层 RSAS：异步竞态拦截与形式化检验", "Section 2 · RSAS 权限层")
    add_picture_fit(c4, IMG_RSAS, 0.50, 1.10, 12.33, 4.45, border=True)
    add_card(
        c4, 0.50, 5.66, 2.96, 1.32,
        "目标代次编号 (epoch_id)",
        ["目标刷新、抓取或交接即递增代次；任何旧代次迟到 VLM 指令一律拒收。"],
        accent=SJTU_RED, fill=BG_ROSE, title_size=12, body_size=10.2,
    )
    add_card(
        c4, 3.62, 5.66, 2.96, 1.32,
        "版本门控 + 双帧确认",
        ["单调指令版本防乱序；连续 2 帧确认防抖动；抓后取消自动隔离并要求撤离 ≥0.14 m。"],
        accent=AMBER_ACCENT, fill=BG_AMBER, title_size=12, body_size=10.2,
    )
    add_card(
        c4, 6.74, 5.66, 2.96, 1.32,
        "穷举 BFS 形式化验证",
        ["单目标 35 态 / 双目标 482 态全部 5 项权限安全性质（P1–P5）实现 0 违例。"],
        accent=BLUE_ACCENT, fill=BG_BLUE, title_size=12, body_size=10.2,
    )
    add_card(
        c4, 9.86, 5.66, 2.96, 1.32,
        "高强度故障注入与对抗",
        ["10,000 序列（150,399 次故障）0 违例；120 局对抗重放误放行 0/120（去门控 120/120）。"],
        accent=TEAL_ACCENT, fill=BG_TEAL, title_size=12, body_size=10.2,
    )

    # [C5 -> Final S10] 2.4 快系统：前视 IK + 有界残差 PPO + 预测安全盾
    c5 = add_content_slide(prs, "2.4  快系统：前视 IK + 有界残差 PPO + 预测安全盾", "Section 2 · 快系统")
    add_card(
        c5, 0.50, 1.15, 4.35, 1.80,
        "1. 前视标称 IK + 有界残差 PPO",
        [
            ("标称骨架：", "0.35 s 传送带前视预测提供稳定抓取路径，避免纯 RL 难以冷启动。"),
            ("残差微调：", "Actor (27→64→64→3) 在 8 并行环境训练 229,376 步，三维残差硬限幅 ±0.015 m。"),
        ],
        accent=TEAL_ACCENT, fill=BG_TEAL, title_size=12.5, body_size=10.5,
    )
    add_card(
        c5, 0.50, 3.08, 4.35, 1.82,
        "2. 0.85 s 预测主动外撤安全盾",
        [
            ("前瞻外推：", "按当前人手速度线性外推 0.85 s 轨迹计算最小预测净空。"),
            ("滞回分层：", "<0.205 m 启动平滑主动外撤，>0.245 m 滞回恢复，<0.105 m 立即触发硬急停。"),
        ],
        accent=SJTU_RED, fill=BG_ROSE, title_size=12.5, body_size=10.5,
    )
    add_card(
        c5, 0.50, 5.03, 4.35, 1.88,
        "3. 相比纯 IK / 低通滤波 IK 的增益",
        [
            ("平滑降干预：", "完整系统末端加加速度 65.5 m/s³、硬干预 57.5 步，均显著优于纯 IK（83.5 / 71.8）与低通 IK（71.1 / 74.6），p_Holm ≤ 0.0012。"),
            ("自碰保障：", "阻尼最小二乘 IK + 本体自碰净空 ≥0.030 m。"),
        ],
        accent=BLUE_ACCENT, fill=BG_BLUE, title_size=12.5, body_size=10.5,
    )
    add_picture_fit(c5, IMG_FAST_E1, 5.02, 1.15, 7.80, 4.65, border=True)
    add_caption_strip(
        c5, 5.02, 5.92, 7.80, 0.99,
        "右图解读：统一 120 局闭环下的任务耗时—硬干预取舍与加加速度分布。有界残差 PPO 在不牺牲成功率的前提下，提前学习绕行与柔顺减速，同时改善安全干预频次与末端运动平滑性。",
        fill=BG_GRAY, accent=SLATE_ACCENT, size=10.5,
    )

    # [C6 -> Final S12] 3.1 统一 120 局闭环对比：内部消融与外部基线
    c6 = add_content_slide(prs, "3.1  统一 120 局闭环对比：内部消融与外部基线（1,080 局）", "Section 3 · 主实验")
    add_picture_fit(c6, IMG_MAIN_RES, 0.45, 1.08, 12.43, 4.25, border=True)
    add_card(
        c6, 0.45, 5.44, 2.98, 1.54,
        "完整系统（实时锚定一致）",
        ["无差错成功率 91.7%，0 碰撞 0 越权，硬干预 57.5，加加速度 65.5 m/s³；24 局实时 RTX 5070 SmolVLM2 复现一致。"],
        accent=SJTU_RED, fill=BG_ROSE, title_size=11.8, body_size=10.0,
    )
    add_card(
        c6, 3.60, 5.44, 2.98, 1.54,
        "去视觉 (V1) / 去 RSAS",
        ["去视觉误委派由 10 升至 22（p_Holm=0.0117），成功率跌至 83.3%；去 RSAS 触发 4,325 拍越权，成功率归零。"],
        accent=AMBER_ACCENT, fill=BG_AMBER, title_size=11.8, body_size=10.0,
    )
    add_card(
        c6, 6.75, 5.44, 2.98, 1.54,
        "去慢系统（仅快控）",
        ["虽靠安全盾保持 0 碰撞，但缺少提前让渡导致硬干预激增 +56.3%（89.9 步），加加速度飙升 +37.4%（90.0 m/s³）。"],
        accent=BLUE_ACCENT, fill=BG_BLUE, title_size=11.8, body_size=10.0,
    )
    add_card(
        c6, 9.90, 5.44, 2.98, 1.54,
        "外部基线客观对比",
        ["规则法 45.8%；纯端到端 BC/PPO 0/60；CBF-QP 紧裕度争抢 20 次、匹配裕度硬干预 100.5（高速碰撞 0 vs 3, p=0.25，加加速度降 66.2%）。"],
        accent=TEAL_ACCENT, fill=BG_TEAL, title_size=11.8, body_size=10.0,
    )

    # [C7 -> Final S13] 3.2 开启重力纯 PD 物理闭环与交互式实时演示
    c7 = add_content_slide(prs, "3.2  开启重力纯 PD 物理闭环与交互式实时演示", "Section 3 · 物理闭环与演示")
    add_picture_fit(c7, IMG_PURE_PD, 0.45, 1.12, 7.95, 5.82, border=True)
    add_card(
        c7, 8.58, 1.12, 4.30, 2.76,
        "Isaac Sim 6.0.1 开启重力纯 PD 实测",
        [
            ("动力学真实性：", "开启重力，仅通过关节 PD 力矩驱动 JAKA ZU7（非运动学瞬移），测试 12 类典型协作与冲突工况。"),
            ("核心指标：", "12/12 场景全部完成、0 碰撞，末端追踪中位误差仅 1.6 mm。"),
            ("客观记录：", "2/12 极端工况下出现短时低于 0.080 m 安全门限（持续 33.3–100.0 ms），已在论文中如实区分“零碰撞”与“净空越界”。"),
        ],
        accent=SJTU_RED, fill=BG_ROSE, title_size=12.5, body_size=10.6,
    )
    add_card(
        c7, 8.58, 4.04, 4.30, 2.90,
        "实时键鼠交互 Demo 与 7 场景录屏",
        [
            ("现场可交互验证：", "已封装 Isaac Sim 6.0.1 + Web HUD 联动演示系统，支持键鼠实时操控人手位置、抓放球、切换手持工具与口头禁委派。"),
            ("一键消融切换：", "支持现场切换“完整系统 / 去慢系统 / 去视觉 / 去 RSAS”直观对比争抢与平滑让渡效果。"),
            ("完整录屏交付：", "已录制 7 场景完整展示视频（含随机传送带流、高速突刺外撤与抓后取消隔离）。"),
        ],
        accent=TEAL_ACCENT, fill=BG_TEAL, title_size=12.5, body_size=10.6,
    )

    # [C8 -> Final S14] 3.3 论文定稿成果、客观边界与真机规划
    c8 = add_content_slide(prs, "3.3  论文定稿成果、客观边界与后续真机规划", "Section 3 · 总结与规划")
    add_card(
        c8, 0.50, 1.22, 3.96, 4.35,
        "① 已完成论文与工程成果",
        [
            ("SCI 正式投稿终稿：", "《面向传送带人机协作分拣的意图感知快慢协同控制方法》已定稿，结构紧凑、术语规范、可复现参数与附录完备。"),
            ("全套实证与统计：", "覆盖 40 帧视觉泛化、35/482 态 BFS 验证、10,000 条故障注入、1,080 局统一闭环（McNemar / 置换 / Holm）及 12 场景纯 PD 闭环。"),
            ("可演示系统：", "Isaac Sim 6.0.1 实时交互 Demo 与 7 场景全流程演示视频均已就绪。"),
        ],
        accent=SJTU_RED, fill=BG_ROSE, title_size=13.5, body_size=11.0,
    )
    add_card(
        c8, 4.68, 1.22, 3.96, 4.35,
        "② 当前客观边界（自查诚实记录）",
        [
            ("主动委派召回保守：", "慢系统目前主要贡献是压低误委派（FP 22→10）与提升运动平滑性，主动委派仍存在漏检（FN=20），未盲目夸大结论。"),
            ("仿真辅助定位边界：", "手部 ROI 当前由仿真三维坐标投影裁剪，尚未完全脱离仿真位置辅助。"),
            ("未见工具样本有限：", "未见绿色卡尺单帧识别率 6/12，跨外观泛化仍属初步验证。"),
        ],
        accent=AMBER_ACCENT, fill=BG_AMBER, title_size=13.5, body_size=11.0,
    )
    add_card(
        c8, 8.86, 1.22, 3.96, 4.35,
        "③ 下一步真机落地与拓展路线",
        [
            ("感知完全独立化：", "接入深度相机 + MediaPipe / YOLO 手部检测，实现端到端纯视觉手部 ROI 裁剪与 3D 骨架追踪。"),
            ("实体 JAKA ZU7 部署：", "迁移至实验室实体 JAKA ZU7 协作臂与真实传送带工位，开展真人手部随机协作与安全评测。"),
            ("柔顺力控与异形件：", "引入末端力/力矩反馈与多指/吸盘混合抓取，拓展至不规则工业零件动态分拣。"),
        ],
        accent=TEAL_ACCENT, fill=BG_TEAL, title_size=13.5, body_size=11.0,
    )
    # Bottom 3-stage milestone strip
    milestones = [
        ("阶段一 · 已完成（2026.12）", "仿真闭环全验证 + SCI 论文定稿 + 实时交互 Demo", SJTU_RED, BG_ROSE),
        ("阶段二 · 近期（真机准备）", "RGB-D 纯视觉手部检测替换仿真投影 + 多工具样本扩充", BLUE_ACCENT, BG_BLUE),
        ("阶段三 · 远期（真机部署）", "实体 JAKA ZU7 真人传送带协作 + 末端柔顺力控抓取", TEAL_ACCENT, BG_TEAL),
    ]
    for i, (mt, md, mc, mf) in enumerate(milestones):
        mx = 0.50 + i * 4.18
        add_card(
            c8, mx, 5.76, 3.96, 1.12,
            mt, [md],
            accent=mc, fill=mf, title_size=11.5, body_size=10.2,
        )

    # ------------------------------------------------------------------
    # 3. Delete the 10 obsolete template slides (indices 3,4,5,7,8,10,11,12,13,14)
    #    then reorder the remaining 15 slides into final presentation order!
    # ------------------------------------------------------------------
    obsolete_indices = [3, 4, 5, 7, 8, 10, 11, 12, 13, 14]
    for idx in reversed(obsolete_indices):
        delete_slide(prs, idx)

    # Remaining 15 slides indices:
    #   0: Cover, 1: TOC, 2: Sec1, 3: Sec2, 4: Sec3, 5: ThankYou
    #   6..14: C0..C8
    final_order = [0, 1, 2, 6, 7, 3, 8, 9, 10, 11, 4, 12, 13, 14, 5]
    reorder_slides(prs, final_order)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    prs.save(OUTPUT_PATH)
    print(f"SUCCESS: Saved {len(prs.slides)}-slide PPTX -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
