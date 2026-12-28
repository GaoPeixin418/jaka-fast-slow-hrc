"""Export final Chinese & English submission manuscripts to journal .docx and IEEE .tex.

Uses pandoc (with -implicit_figures to prevent duplicate captions and native OMML math)
followed by python-docx academic styling (SimSun/SimHei/Times New Roman, three-line
tables, keep-with-next on captions/titles, centered figures), plus a clean compile-ready
IEEEtran LaTeX (.tex) generator for the English SCI manuscript.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(r"D:\jaka_vla_paper\paper")
ZH_MD = ROOT / "zh_journal" / "paper_zh_final_submission.md"
EN_MD = ROOT / "en_ieee" / "paper_en_final_submission.md"

ZH_DOCX = ROOT / "zh_journal" / "传送带人机协作分拣中的意图驱动任务让渡_投稿终稿.docx"
EN_DOCX = ROOT / "en_ieee" / "Intent_Driven_Task_Delegation_HRC_IEEE_Final.docx"
EN_TEX = ROOT / "en_ieee" / "paper_en_ieee_final.tex"


def preprocess_md_for_pandoc(md_text: str, base_dir: Path) -> str:
    """Resolve relative image paths to absolute paths and strip alt text to prevent duplicate captions."""
    def _repl(m: re.Match) -> str:
        rel = m.group(1).strip()
        abs_p = (base_dir / rel).resolve()
        return f"![]({abs_p.as_posix()})"
    return re.sub(r"!\[[^\]]*\]\(([^)]+)\)", _repl, md_text)


def set_table_three_line(table) -> None:
    """Apply clean academic three-line table borders (top 1.5pt, header bottom 0.75pt, bottom 1.5pt)."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    # Remove any existing borders
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
        '  <w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
        '  <w:left w:val="none"/>'
        '  <w:right w:val="none"/>'
        '  <w:insideH w:val="none"/>'
        '  <w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

    # Header row bottom border
    if len(table.rows) > 0:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcBorders")):
                tcPr.remove(old)
            tcPr.append(parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                '  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="1E293B"/>'
                '</w:tcBorders>'
            ))


def style_docx(docx_path: Path, lang: str) -> None:
    doc = Document(str(docx_path))

    # Page setup: A4, standard academic margins
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.4)
        sec.bottom_margin = Cm(2.4)
        sec.left_margin = Cm(2.4)
        sec.right_margin = Cm(2.4)

    body_font = "Times New Roman"
    zh_font = "宋体" if lang == "zh" else "Times New Roman"
    head_zh_font = "黑体" if lang == "zh" else "Times New Roman"

    # Normal style
    normal = doc.styles["Normal"]
    normal.font.name = body_font
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), zh_font)
    rFonts.set(qn("w:ascii"), body_font)
    rFonts.set(qn("w:hAnsi"), body_font)

    # Style paragraphs
    for p in doc.paragraphs:
        txt = p.text.strip()
        style_name = p.style.name if p.style else ""

        # Check if paragraph contains an inline image
        has_drawing = bool(p._p.findall(".//" + qn("w:drawing")))
        if has_drawing:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            # Scale image cleanly to fit text width (~15.5 cm)
            for extent in p._p.findall(".//" + qn("wp:extent")):
                cx = int(extent.get("cx", 0))
                cy = int(extent.get("cy", 0))
                max_cx = int(15.6 * 360000)  # 15.6 cm in EMU
                if cx > max_cx and cx > 0:
                    ratio = max_cx / cx
                    extent.set("cx", str(max_cx))
                    extent.set("cy", str(int(cy * ratio)))
            continue

        if style_name.startswith("Heading 1"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(8)
            for r in p.runs:
                r.font.name = body_font
                r.font.size = Pt(16)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
                r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), head_zh_font)
        elif style_name.startswith("Heading 2"):
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                r.font.name = body_font
                r.font.size = Pt(12.5)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
                r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), head_zh_font)
        elif style_name.startswith("Heading 3") or style_name.startswith("Heading 4"):
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                r.font.name = body_font
                r.font.size = Pt(11)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
                r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), head_zh_font)
        elif re.match(r"^(图\s*\d+|Fig\.\s*\d+)", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(8)
            for r in p.runs:
                r.font.size = Pt(9.0)
                r.font.name = body_font
                r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), zh_font)
        elif re.match(r"^(表\s*\d+|TABLE\s+[IVX]+)", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                r.font.size = Pt(9.5)
                r.font.bold = True
                r.font.name = body_font
                r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), head_zh_font)
        else:
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_after = Pt(4)
            for r in p.runs:
                r.font.name = body_font
                if r.font.size is None:
                    r.font.size = Pt(10.5)
                r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), zh_font)

    # Style all tables as three-line academic tables
    for tbl in doc.tables:
        set_table_three_line(tbl)
        for r_idx, row in enumerate(tbl.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.line_spacing = 1.1
                    for r in p.runs:
                        r.font.name = body_font
                        r.font.size = Pt(8.8)
                        if r_idx == 0:
                            r.font.bold = True
                        r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), zh_font)

    doc.save(str(docx_path))


def export_docx(md_path: Path, out_docx: Path, lang: str) -> None:
    raw = md_path.read_text(encoding="utf-8")
    clean_md = preprocess_md_for_pandoc(raw, md_path.parent)
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tmp:
        tmp.write(clean_md)
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            "pandoc",
            str(tmp_path),
            "-f", "markdown-implicit_figures+tex_math_dollars+pipe_tables",
            "-t", "docx",
            "-o", str(out_docx),
        ]
        subprocess.run(cmd, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)
    style_docx(out_docx, lang)
    print(f"Exported styled DOCX: {out_docx}")


def export_ieee_latex(en_md_path: Path, out_tex: Path) -> None:
    """Convert paper_en_final_submission.md into clean compile-ready IEEEtran LaTeX."""
    text = en_md_path.read_text(encoding="utf-8")

    # Use pandoc to convert body sections cleanly, then wrap in IEEEtran template
    # First split into parts: Title/Abstract/IndexTerms, Body, References
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip()
    abs_line = ""
    kw_line = ""
    body_start = 0
    ref_start = len(lines)

    for i, ln in enumerate(lines):
        if ln.startswith("**Abstract—**"):
            abs_line = ln.replace("**Abstract—**", "").strip()
        elif ln.startswith("**Index Terms—**"):
            kw_line = ln.replace("**Index Terms—**", "").strip()
        elif ln.startswith("## I. Introduction"):
            body_start = i
        elif ln.startswith("## References"):
            ref_start = i

    def md_inline_to_tex(s: str) -> str:
        # Preserve math $...$ while converting inline markdown
        parts = re.split(r"(\$\$[\s\S]*?\$\$|\$[^$]+\$)", s)
        out = []
        for idx, pt in enumerate(parts):
            if idx % 2 == 1:
                out.append(pt)
                continue
            pt = pt.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
            pt = re.sub(r"`([^`]+)`", lambda m: r"\texttt{" + m.group(1).replace("_", r"\_") + "}", pt)
            pt = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", pt)
            pt = re.sub(r"\*([^*]+)\*", r"\\emph{\1}", pt)
            pt = pt.replace("→", r"$\rightarrow$").replace("—", "---").replace("–", "--")
            pt = pt.replace("“", "``").replace("”", "''")
            # Escape remaining unescaped underscores
            pt = re.sub(r"(?<!\\)_", r"\_", pt)
            out.append(pt)
        return "".join(out)

    # Convert body via pandoc for rock-solid tables/math/lists, then post-process for IEEEtran
    body_md = "\n".join(lines[body_start:ref_start])
    # Replace markdown image + caption pairs with placeholders so we emit exact IEEE figure* blocks
    fig_blocks: list[tuple[str, str]] = []
    def _cap_fig(m: re.Match) -> str:
        img_path = m.group(1).strip()
        cap = m.group(2).strip()
        idx = len(fig_blocks)
        fig_blocks.append((img_path, cap))
        return f"\n\nIEEEFIGPLACEHOLDER{idx}\n\n"

    body_md = re.sub(
        r"!\[[^\]]*\]\(([^)]+)\)\s*\n+\*\*Fig\.\s*\d+\.\*\*\s*([^\n]+)",
        _cap_fig,
        body_md,
    )

    # Convert display equations with \tag{N} into standard \begin{equation}...\end{equation}
    eq_blocks: list[str] = []
    def _cap_eq(m: re.Match) -> str:
        eq_inner = re.sub(r"\\tag\{\d+\}", "", m.group(1)).strip()
        idx = len(eq_blocks)
        eq_blocks.append(eq_inner)
        return f"\n\nIEEEEQPLACEHOLDER{idx}\n\n"

    body_md = re.sub(r"\$\$\s*([\s\S]*?)\s*\$\$", _cap_eq, body_md)

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tmp:
        tmp.write(body_md)
        tmp_path = Path(tmp.name)
    try:
        res = subprocess.run(
            ["pandoc", str(tmp_path), "-f", "markdown+tex_math_dollars+pipe_tables", "-t", "latex"],
            capture_output=True, text=True, encoding="utf-8", check=True
        )
        body_tex = res.stdout
    finally:
        tmp_path.unlink(missing_ok=True)

    # Clean pandoc section labels/hypertargets and normalize IEEE section commands
    body_tex = re.sub(r"\\hypertarget\{[^}]*\}\{%\n?", "", body_tex)
    body_tex = re.sub(r"\\label\{[^}]*\}\}", "", body_tex)
    body_tex = re.sub(r"\\subsection\{[IVX]+\.\s*([^}]+)\}", r"\\section{\1}", body_tex)
    body_tex = re.sub(r"\\subsubsection\{[A-Z]\.\s*([^}]+)\}", r"\\subsection{\1}", body_tex)
    body_tex = body_tex.replace(r"\tightlist", "")
    # Replace longtable with IEEE table* + booktabs
    body_tex = re.sub(r"\\begin\{longtable\}\[\]\{@\{\}([^@]+)@\{\}\}", r"\\begin{table*}[!t]\n\\centering\n\\begin{tabular}{\1}", body_tex)
    body_tex = body_tex.replace(r"\end{longtable}", r"\end{tabular}" + "\n" + r"\end{table*}")
    body_tex = re.sub(r"\\endfirsthead[\s\S]*?\\endhead", "", body_tex)
    body_tex = body_tex.replace(r"\endhead", "")

    # Restore equations
    for idx, eq in enumerate(eq_blocks):
        body_tex = body_tex.replace(
            f"IEEEEQPLACEHOLDER{idx}",
            f"\\begin{{equation}}\n{eq}\n\\end{{equation}}"
        )

    # Restore figures as IEEE figure* environments pointing to ../figures_en_final/figX.png
    for idx, (img_path, cap) in enumerate(fig_blocks):
        fig_tex = (
            "\\begin{figure*}[!t]\n"
            "  \\centering\n"
            f"  \\includegraphics[width=0.96\\textwidth]{{{img_path}}}\n"
            f"  \\caption{{{md_inline_to_tex(cap)}}}\n"
            f"  \\label{{fig:fig{idx + 1}}}\n"
            "\\end{figure*}"
        )
        body_tex = body_tex.replace(f"IEEEFIGPLACEHOLDER{idx}", fig_tex)

    # Build IEEE bibliography
    ref_lines = [ln.strip() for ln in lines[ref_start + 1:] if ln.strip().startswith("[")]
    bib_items = []
    for ln in ref_lines:
        m = re.match(r"^\[(\d+)\]\s*(.+)$", ln)
        if m:
            num, content = m.group(1), m.group(2)
            bib_items.append(f"\\bibitem{{ref{num}}} {md_inline_to_tex(content)}")

    tex_doc = f"""\\documentclass[lettersize,journal]{{IEEEtran}}
\\usepackage{{amsmath,amssymb,amsfonts}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{array}}
\\usepackage{{cite}}
\\usepackage{{url}}
\\usepackage{{hyperref}}

\\begin{{document}}

\\title{{{md_inline_to_tex(title)}}}

\\author{{Author Name(s) \\thanks{{Manuscript received ...; revised ...}}}}

\\maketitle

\\begin{{abstract}}
{md_inline_to_tex(abs_line)}
\\end{{abstract}}

\\begin{{IEEEkeywords}}
{md_inline_to_tex(kw_line)}
\\end{{IEEEkeywords}}

{body_tex}

\\begin{{thebibliography}}{{20}}
{chr(10).join(bib_items)}
\\end{{thebibliography}}

\\end{{document}}
"""
    out_tex.write_text(tex_doc, encoding="utf-8")
    print(f"Exported IEEE LaTeX: {out_tex}")


def main() -> None:
    export_docx(ZH_MD, ZH_DOCX, lang="zh")
    export_docx(EN_MD, EN_DOCX, lang="en")
    export_ieee_latex(EN_MD, EN_TEX)


if __name__ == "__main__":
    main()
