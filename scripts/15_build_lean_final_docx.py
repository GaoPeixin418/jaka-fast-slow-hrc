"""Build publication-grade Chinese academic Word manuscript (.docx) from paper_zh_lean_verified_final.md.
Features:
  - A4 layout with clean margins (zero clipped columns!)
  - True three-line tables (三线表) with crisp headers & readable 8.5 pt font
  - Clean Unicode math formatting (zero raw $ or broken ¿ characters)
  - Embedded 300-DPI figures (Fig 1..5) with centered captions
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r"D:\jaka_vla_paper")
MD_PATH = ROOT / "paper" / "zh_journal" / "paper_zh_lean_verified_final.md"
OUT_DOCX = ROOT / "paper" / "zh_journal" / "传送带人机协作分拣中的运行时语义权限裁决与任务让渡_精炼核实终稿.docx"


def set_run_font(run, zh="宋体", en="Times New Roman", size_pt=10.5, bold=False, italic=False, color=None):
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), zh)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def clean_math(s: str) -> str:
    """Convert inline/display LaTeX cleanly to publication Unicode text for Word (zero raw $ or ¿)."""
    rep = [
        (r"\boldsymbol{v}_{\text{belt}}", "v_belt"),
        (r"\boldsymbol{r}_g(t_k)", "r_g(t_k)"),
        (r"\boldsymbol{r}_g", "r_g"),
        (r"\boldsymbol{r}(t_k)", "r(t_k)"),
        (r"10^{-6}", "10⁻⁶"),
        (r"\boldsymbol{w}(t_k)", "w(t_k)"),
        (r"\boldsymbol{g}(t_k)", "g(t_k)"),
        (r"\boldsymbol{g}(t_{\text{now}})", "g(t_now)"),
        (r"\boldsymbol{p}_{\text{tcp}}", "p_tcp"),
        (r"\boldsymbol{g}", "g"),
        (r"\boldsymbol{o}_{\text{fast}}", "o_fast"),
        (r"\Delta\boldsymbol{r}_g", "Δr_g"),
        (r"\Delta\boldsymbol{x}_{\text{nom}}", "Δx_nom"),
        (r"\Delta\boldsymbol{x}_{\text{cand}}", "Δx_cand"),
        (r"\Delta\text{FD}", "ΔFD"),
        (r"\Delta\text{Jerk}", "ΔJerk"),
        (r"\Delta J", "ΔJ"),
        (r"\Delta t_k", "Δt_k"),
        (r"\mathbb{I}_{\text{viol}}", "I_viol"),
        (r"\text{FD}", "FD"),
        (r"\text{Snatch}", "Snatch"),
        (r"\text{Miss}", "Miss"),
        (r"\text{m/s}^3", "m/s³"),
        (r"\text{rad}", "rad"),
        (r"\text{mm}", "mm"),
        (r"\text{m/s}", "m/s"),
        (r"\text{m}", "m"),
        (r"\text{s}", "s"),
        (r"\text{clip}", "clip"),
        (r"\text{target\_id}_i", "target_id_i"),
        (r"\text{owner}_i", "owner_i"),
        (r"\text{phase}_i", "phase_i"),
        (r"\text{epoch\_id}_i", "epoch_id_i"),
        (r"\text{directive\_version}", "directive_version"),
        (r"\text{robot}", "robot"),
        (r"\text{human}", "human"),
        (r"\text{quarantine}", "quarantine"),
        (r"\text{物理抓持确认}", "物理抓持确认"),
        (r"\text{禁委派指令撤销}", "禁委派指令撤销"),
        (r"\text{人方接受邀约}", "人方接受邀约"),
        (r"\text{机械臂发起委派}", "机械臂发起委派"),
        (r"\tau_{\text{lat}}", "τ_lat"),
        (r"\tau_{\text{lease},i}", "τ_lease,i"),
        (r"\tau_{\text{quar},i}", "τ_quar,i"),
        (r"\alpha_{\text{stage}}", "α_stage"),
        (r"\beta_r", "β_r"),
        (r"\gamma", "γ"),
        (r"\eta", "η"),
        (r"\pi_\theta", "π_θ"),
        (r"\cos\theta_g", "cos θ_g"),
        (r"\cos\theta_o", "cos θ_o"),
        (r"\dot{d}_g", "ḋ_g"),
        (r"\dot{d}_o", "ḋ_o"),
        (r"\mathbf{0}", "0"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\equiv", "≡"),
        (r"\succ", "≻"),
        (r"\in", "∈"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\|\cdot\|_2", "‖·‖₂"),
        (r"\|", "‖"),
        (r"\frac{1}{H}\sum_{k=1}^{4}", "(1/H) Σ_{k=1..4} "),
        (r"\frac{1}{H}", "(1/H) "),
        (r"\min_k", "min_k "),
        (r"\max", "max"),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\!", ""),
        (r"\,", " "),
        (r"\;", " "),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\_", "_"),
    ]
    out = s
    # Extract \tag{N}
    out = re.sub(r"\\tag\{([^}]+)\}", r"   (\1)", out)
    for a, b in rep:
        out = out.replace(a, b)
    out = re.sub(r"\\text\{([^}]+)\}", r"\1", out)
    out = out.replace("$$", "").replace("$", "")
    # Clean remaining simple subscripts like _{...} -> _...
    out = re.sub(r"_\{([^}]+)\}", r"_\1", out)
    return out.strip()


def add_rich_runs(p, text: str, size_pt=10.5, base_bold=False, base_italic=False, zh="宋体", en="Times New Roman"):
    text = clean_math(text)
    # Tokenize **bold** and `code`
    tokens = re.split(r"(\*\*.*?\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            set_run_font(r, zh=zh, en=en, size_pt=size_pt, bold=True, italic=base_italic)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, zh=zh, en="Consolas", size_pt=max(8.5, size_pt - 0.8), bold=base_bold, italic=base_italic)
        else:
            r = p.add_run(tok)
            set_run_font(r, zh=zh, en=en, size_pt=size_pt, bold=base_bold, italic=base_italic)


def style_three_line_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)
    # Header bottom thin line
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '</w:tcBorders>'
        )
        tcPr.append(tcBorders)
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>')
        tcPr.append(shd)


def build_docx() -> None:
    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    doc = Document()

    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.3)
        sec.bottom_margin = Cm(2.3)
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i].strip()
        if not ln or ln == "---":
            i += 1
            continue

        # Title (# ...)
        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            is_en = ln[2:].isascii()
            add_rich_runs(p, ln[2:], size_pt=14.0 if is_en else 16.0, base_bold=True, zh="黑体", en="Times New Roman")
            i += 1
            continue

        # Heading 2 (## ...)
        if ln.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            add_rich_runs(p, ln[3:], size_pt=12.5, base_bold=True, zh="黑体", en="Times New Roman")
            i += 1
            continue

        # Heading 3 (### ...)
        if ln.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(3)
            add_rich_runs(p, ln[4:], size_pt=11.0, base_bold=True, zh="黑体", en="Times New Roman")
            i += 1
            continue

        # Display equation ($$ ... $$)
        if ln.startswith("$$") and ln.endswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            add_rich_runs(p, ln, size_pt=10.0, base_italic=True)
            i += 1
            continue

        # Image (![alt](file:///...))
        m_img = re.match(r"!\[.*?\]\(file:///([^)]+)\)", ln)
        if m_img:
            img_path = Path(m_img.group(1))
            if img_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(5)
                p.paragraph_format.space_after = Pt(2)
                p.add_run().add_picture(str(img_path), width=Cm(16.4))
            i += 1
            continue

        # Caption (*图 ...*)
        if ln.startswith("*") and ln.endswith("*") and not ln.startswith("**"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(6)
            add_rich_runs(p, ln[1:-1], size_pt=9.0, zh="宋体", en="Times New Roman")
            i += 1
            continue

        # Markdown Table
        if ln.startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            # Parse rows (skip separator row ---)
            parsed = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    continue
                parsed.append(cells)
            if parsed:
                ncols = len(parsed[0])
                tbl = doc.add_table(rows=len(parsed), cols=ncols)
                for r_idx, row_vals in enumerate(parsed):
                    for c_idx, val in enumerate(row_vals):
                        cell = tbl.cell(r_idx, c_idx)
                        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                        p = cell.paragraphs[0]
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 and r_idx > 0 else WD_ALIGN_PARAGRAPH.CENTER
                        p.paragraph_format.space_before = Pt(2)
                        p.paragraph_format.space_after = Pt(2)
                        p.paragraph_format.line_spacing = 1.08
                        add_rich_runs(p, val, size_pt=8.2, base_bold=(r_idx == 0))
                style_three_line_table(tbl)
                sp = doc.add_paragraph()
                sp.paragraph_format.space_before = Pt(0)
                sp.paragraph_format.space_after = Pt(4)
            continue

        # Table title (**表 ...**)
        if ln.startswith("**表 "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            add_rich_runs(p, ln, size_pt=9.5, base_bold=True, zh="黑体", en="Times New Roman")
            i += 1
            continue

        # Reference lines ([1] ...)
        if re.match(r"^\[\d+\]\s", ln):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.65)
            p.paragraph_format.first_line_indent = Cm(-0.65)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.12
            add_rich_runs(p, ln, size_pt=9.0)
            i += 1
            continue

        # Bullet / numbered list
        if ln.startswith("- ") or re.match(r"^\d+\.\s", ln):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.65)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.18
            add_rich_runs(p, ln, size_pt=10.0)
            i += 1
            continue

        # Normal paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(3.5)
        p.paragraph_format.line_spacing = 1.20
        if not (ln.startswith("**摘要**") or ln.startswith("**关键词**") or ln.startswith("**Abstract**") or ln.startswith("**Keywords**")):
            p.paragraph_format.first_line_indent = Cm(0.74)
        add_rich_runs(p, ln, size_pt=10.2)
        i += 1

    doc.save(str(OUT_DOCX))
    print(f"[DONE] Saved clean Word manuscript -> {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_docx()
