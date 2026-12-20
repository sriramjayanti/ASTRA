"""Build HWA26-WM33_docs.docx / .pdf from the controlled Markdown source.

The report uses genuine artifacts under docs/final and measured JSON files.
Figures and tables are auto-numbered; a two-pass PDF conversion resolves
chapter, figure and table page numbers for a clickable manual TOC.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "final"
SRC = ROOT / ".cache" / "doc_part1.md"
DOCX = ROOT / "HWA26-WM33_docs.docx"
PDF = ROOT / "HWA26-WM33_docs.pdf"
SOFFICE = Path(r"C:\Program Files\LibreOffice\program\soffice.bin")
NAVY = RGBColor(0x0B, 0x25, 0x45)
TEAL = RGBColor(0x0E, 0x74, 0x90)
GREY = RGBColor(0x64, 0x74, 0x8B)
DARK = RGBColor(0x1E, 0x29, 0x3B)

BLOCKS: List[Dict[str, Any]] = []
FIG_KEYS: List[str] = []
TAB_KEYS: List[str] = []
FIG_NUM: Dict[str, int] = {}
TAB_NUM: Dict[str, int] = {}
FIG_DATA: Dict[str, Dict[str, Any]] = {}
TAB_DATA: Dict[str, Dict[str, Any]] = {}
HEADINGS: List[Tuple[int, str, str]] = []

WIDTHS = {
    "arch": 17.0, "baseline": 9.0, "ml": 17.0, "dsp": 17.0, "beam": 17.0,
    "blind": 17.0, "auth": 17.0, "reporting": 17.0, "deployment": 17.0,
    "r1_ui": 17.0, "r1_preset": 17.0, "r1_latency": 15.0, "r1_bursts": 15.0,
    "r1_waveforms": 17.0, "r2_dataset": 16.0, "r2_acc": 15.0, "r2_models": 14.0,
    "r2_conf": 14.0, "r2_crc_snr": 15.0, "r2_crc_mod": 16.0, "r2_topk2": 16.0,
    "r2_lat": 12.0, "r3_ui": 17.0, "r3_frame2": 17.0, "r3_fallback_mod": 16.0,
    "r3_fallback_total": 13.0, "login": 17.0, "login_te": 17.0,
    "r4_analyst": 17.0, "r4_admin": 17.0, "r4_audit": 17.0, "r4_rate": 17.0,
    "r5_te": 17.0, "r5_hi": 17.0, "r5_360": 9.0, "r5_onboard": 11.0,
    "nfr_perf": 12.0, "nfr_cov": 13.0,
}


def parse_source() -> None:
    lines = SRC.read_text(encoding="utf-8").splitlines()
    i = 0
    table_marker = None
    pending_table_rows: List[List[str]] = []
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("[[FIG:"):
            body = line[len("[[FIG:"):-2]
            key, rest = body.split("|", 1)
            path, rest = rest.split("|", 1)
            caption, req = rest.split("|", 1)
            FIG_KEYS.append(key)
            FIG_DATA[key] = {"key": key, "path": path, "caption": caption, "req": req}
            BLOCKS.append({"type": "figure", "key": key})
            i += 1
            continue
        if line.startswith("[[TABLE:"):
            body = line[len("[[TABLE:"):-2]
            key, rest = body.split("|", 1)
            caption, req = rest.split("|", 1)
            TAB_KEYS.append(key)
            TAB_DATA[key] = {"key": key, "caption": caption, "req": req}
            # gather the following pipe table
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw = lines[i].strip()
                cells = [c.strip() for c in raw.strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            BLOCKS.append({"type": "table", "key": key, "rows": rows})
            continue
        if line.startswith("# "):
            title = line[2:].strip()
            HEADINGS.append((1, title, ""))
            BLOCKS.append({"type": "heading", "level": 1, "text": title})
        elif line.startswith("## "):
            title = line[3:].strip()
            HEADINGS.append((2, title, ""))
            BLOCKS.append({"type": "heading", "level": 2, "text": title})
        elif line.startswith("### "):
            title = line[4:].strip()
            HEADINGS.append((3, title, ""))
            BLOCKS.append({"type": "heading", "level": 3, "text": title})
        elif line.startswith("[[PAGEBREAK]]"):
            BLOCKS.append({"type": "pagebreak"})
        elif line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            BLOCKS.append({"type": "code", "text": "\n".join(code)})
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:].strip())
                i += 1
            BLOCKS.append({"type": "bullets", "items": items})
            continue
        elif re.match(r"^\d+\. ", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i]):
                items.append(re.sub(r"^\d+\. ", "", lines[i]).strip())
                i += 1
            BLOCKS.append({"type": "numbered", "items": items})
            continue
        elif line.startswith("> "):
            quote = []
            while i < len(lines) and lines[i].startswith("> "):
                quote.append(lines[i][2:].strip())
                i += 1
            BLOCKS.append({"type": "quote", "text": " ".join(quote)})
            continue
        elif line == "":
            i += 1
            continue
        else:
            para = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "- ", "```", "[[", ">")) and not re.match(r"^\d+\. ", lines[i]):
                para.append(lines[i].strip())
                i += 1
            BLOCKS.append({"type": "paragraph", "text": " ".join(para)})
            continue
        i += 1
    for n, key in enumerate(FIG_KEYS, start=1):
        FIG_NUM[key] = n
    for n, key in enumerate(TAB_KEYS, start=1):
        TAB_NUM[key] = n


def shade(cell, color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def set_cell_margins(table, top=40, start=70, bottom=40, end=70) -> None:
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", start), ("bottom", bottom), ("right", end)):
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def add_page_field(paragraph):
    run = paragraph.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin"); run._r.append(fld1)
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "; run._r.append(instr)
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end"); run._r.append(fld2)


def add_num_pages_field(paragraph):
    run = paragraph.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin"); run._r.append(fld1)
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " NUMPAGES "; run._r.append(instr)
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end"); run._r.append(fld2)


def add_bookmark(paragraph, name: str, bid: int) -> None:
    start = OxmlElement("w:bookmarkStart"); start.set(qn("w:id"), str(bid)); start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd"); end.set(qn("w:id"), str(bid))
    if paragraph.runs:
        paragraph.runs[0]._r.addprevious(start)
        paragraph.runs[-1]._r.addnext(end)


def add_hyperlink(paragraph, text: str, anchor: str, color: str = "0E7490", bold: bool = False):
    h = OxmlElement("w:hyperlink"); h.set(qn("w:anchor"), anchor)
    r = OxmlElement("w:r"); rPr = OxmlElement("w:rPr")
    c = OxmlElement("w:color"); c.set(qn("w:val"), color); rPr.append(c)
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "18"); rPr.append(sz)
    if bold:
        b = OxmlElement("w:b"); rPr.append(b)
    r.append(rPr)
    t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = text; r.append(t)
    h.append(r); paragraph._p.append(h)


def replace_tokens(text: str, page_map: Dict[str, int], fig_pages: Dict[str, int], tab_pages: Dict[str, int]) -> str:
    def sub(m):
        kind, key = m.group(1), m.group(2)
        if kind == "PAGE":
            return str(page_map.get(key, "00"))
        if kind == "FIGNUM":
            return str(FIG_NUM.get(key, "?"))
        if kind == "TABNUM":
            return str(TAB_NUM.get(key, "?"))
        if kind == "FIGPAGE":
            return str(fig_pages.get(key, "00"))
        if kind == "TABPAGE":
            return str(tab_pages.get(key, "00"))
        return m.group(0)
    return re.sub(r"\[\[(PAGE|FIGNUM|TABNUM|FIGPAGE|TABPAGE):([^\]]+)\]\]", sub, text)


def add_inline(paragraph, text: str, size=10, color=DARK, italic=False):
    # token replacement has already happened; split on simple markdown emphasis
    parts = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text)
    indic = any(0x0900 <= ord(ch) <= 0x097F or 0x0C00 <= ord(ch) <= 0x0C7F for ch in text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = paragraph.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*") and part.endswith("*"):
            r = paragraph.add_run(part[1:-1]); r.italic = True
        elif part.startswith("`") and part.endswith("`"):
            r = paragraph.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(size - .8)
        else:
            r = paragraph.add_run(part)
        r.font.name = "Consolas" if r.font.name == "Consolas" else ("Nirmala UI" if indic else "Segoe UI")
        if r.font.size is None: r.font.size = Pt(size)
        try:
            if indic and r._element.rPr is not None and r._element.rPr.rFonts is not None:
                r._element.rPr.rFonts.set(qn("w:cs"), "Nirmala UI")
        except Exception:
            pass
        r.font.color.rgb = color
        if italic: r.italic = True


def add_picture(doc, fig_key: str, caption_prefix: str) -> None:
    data = FIG_DATA[fig_key]
    path = OUT / data["path"]
    if not path.exists():
        raise FileNotFoundError(path)
    with Image.open(path) as im:
        w, h = im.size
    width = WIDTHS.get(fig_key, 16.5)
    # keep tall images within a page
    ratio = h / max(w, 1)
    if width * ratio > 21.0:
        width = 21.0 / ratio
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    pic = run.add_picture(str(path), width=Cm(width))
    # alt text for accessibility where the host supports it
    try:
        docPr = pic._inline.graphic.graphicData.pic.nvPicPr.cNvPr
        docPr.set("descr", data["caption"])
    except Exception:
        pass
    p.paragraph_format.keep_with_next = True
    cap = doc.add_paragraph(style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline(cap, f"**Figure {FIG_NUM[fig_key]} — {caption_prefix}**", size=8.5, color=GREY)
    req = doc.add_paragraph(style="Caption")
    req.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline(req, f"Requirement: {data['req']}", size=8, color=GREY, italic=True)
    req.paragraph_format.space_after = Pt(8)


def add_table_block(doc, block: Dict[str, Any], page_map, fig_pages, tab_pages) -> None:
    data = TAB_DATA[block["key"]]
    cap = doc.add_paragraph(style="Caption")
    cap.paragraph_format.keep_with_next = True
    add_inline(cap, f"**Table {TAB_NUM[block['key']]} — {data['caption']}**", size=9, color=NAVY)
    req = doc.add_paragraph(style="Caption")
    req.paragraph_format.keep_with_next = True
    add_inline(req, f"Requirement: {data['req']}", size=8, color=GREY, italic=True)
    rows = block["rows"]
    if not rows:
        return
    ncols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_cell_margins(table)
    # set sensible relative widths by column count
    widths = {
        2: [4.0, 12.5], 3: [3.2, 6.5, 7.3], 4: [1.2, 4.0, 6.0, 5.3],
        5: [2.2, 3.5, 3.3, 3.5, 4.0], 6: [1.3, 3.6, 2.8, 3.0, 2.8, 3.0],
    }.get(ncols, [16.5 / ncols] * ncols)
    for ri, row in enumerate(rows):
        tr = table.rows[ri]
        trPr = tr._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit"); cant.set(qn("w:val"), "true"); trPr.append(cant)
        if ri == 0:
            hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true"); trPr.append(hdr)
        for ci, value in enumerate(row):
            cell = tr.cells[ci]
            cell.width = Cm(widths[ci] if ci < len(widths) else 16.5 / ncols)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
            add_inline(p, replace_tokens(value, page_map, fig_pages, tab_pages),
                       size=7.6 if ncols >= 5 else 8.2,
                       color=RGBColor(255, 255, 255) if ri == 0 else DARK)
            if ri == 0:
                shade(cell, "0B2545")
                for run in p.runs: run.bold = True
            elif ri % 2 == 0:
                shade(cell, "F7F8FA")
    # small spacer after table
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4)


def build(page_map, fig_pages, tab_pages):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0); sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.9); sec.bottom_margin = Cm(1.8)
    sec.left_margin = Cm(2.0); sec.right_margin = Cm(2.0)
    sec.header_distance = Cm(.8); sec.footer_distance = Cm(.8)
    sec.different_first_page_header_footer = True
    styles = doc.styles
    from docx.enum.style import WD_STYLE_TYPE
    for sname in ("TOC 1", "TOC 2", "List Paragraph", "Caption"):
        if sname not in [s.name for s in styles]:
            styles.add_style(sname, WD_STYLE_TYPE.PARAGRAPH)
    normal = styles["Normal"]
    normal.font.name = "Segoe UI"; normal.font.size = Pt(10); normal.font.color.rgb = DARK
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.10
    for name, size, color in [("Heading 1", 20, NAVY), ("Heading 2", 14, TEAL), ("Heading 3", 11.5, NAVY)]:
        st = styles[name]
        st.font.name = "Segoe UI"; st.font.size = Pt(size); st.font.bold = True; st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        st.paragraph_format.space_after = Pt(7 if name == "Heading 1" else 5)
        st.paragraph_format.keep_with_next = True
    styles["Heading 1"].paragraph_format.page_break_before = True

    # header/footer (not first page)
    header = sec.header.paragraphs[0]
    header.text = "ASTRA · HWA26-WM33 · Phase 2 Technical Documentation · Implementation and Evidence"
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for r in header.runs:
        r.font.name = "Segoe UI"; r.font.size = Pt(8); r.font.color.rgb = GREY
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if not footer.runs:
        footer.add_run()
    footer.runs[0].text = "Page "
    add_page_field(footer)
    footer.add_run(" of ")
    add_num_pages_field(footer)
    for r in footer.runs:
        r.font.name = "Segoe UI"; r.font.size = Pt(8); r.font.color.rgb = GREY

    # ---------------- cover
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run("HACKWITHADITYA 2026 · GRAND FINALE")
    r.font.name = "Segoe UI"; r.font.size = Pt(10); r.font.bold = True; r.font.color.rgb = TEAL
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(55)
    r = p.add_run("ASTRA"); r.font.name = "Segoe UI"; r.font.size = Pt(48); r.font.bold = True; r.font.color.rgb = NAVY
    p = doc.add_paragraph()
    r = p.add_run("Autonomous Signal Triage, Recovery & Analysis"); r.font.name = "Segoe UI"; r.font.size = Pt(18); r.font.color.rgb = TEAL
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(18)
    r = p.add_run("Phase 2 Technical Documentation"); r.font.name = "Segoe UI"; r.font.size = Pt(23); r.font.bold = True; r.font.color.rgb = DARK
    p = doc.add_paragraph()
    r = p.add_run("Implementation, Experimental Validation and Evidence"); r.font.name = "Segoe UI"; r.font.size = Pt(13); r.font.color.rgb = GREY
    cover = OUT / "figures" / "fig_cover_signal.png"
    if cover.exists():
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(28)
        p.add_run().add_picture(str(cover), width=Cm(16.2))
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(18)
    r = p.add_run("Team Code: HWA26-WM33"); r.font.name = "Segoe UI"; r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = NAVY
    p = doc.add_paragraph()
    r = p.add_run("Submission category: Phase 2 — AI Evaluation  ·  20 December 2026")
    r.font.name = "Segoe UI"; r.font.size = Pt(10); r.font.color.rgb = GREY
    doc.add_page_break()

    # ---------------- document control
    dc = doc.add_heading("Document Control and Evidence Notice", level=1)
    dc.paragraph_format.page_break_before = False
    # This front-matter heading is not a chapter; it is still useful in the outline.
    p = doc.add_paragraph()
    add_inline(p, "This report is the final technical documentation for the ASTRA Phase-2 submission. It is written for a technical evaluator who may be an RF engineer, signal-processing researcher, machine-learning engineer, software architect or student. The first explanation of each topic is deliberately plain language; the technical detail and equations follow.", 10)
    p = doc.add_paragraph()
    add_inline(p, "**Anonymity and evidence boundary.** The document uses only the team code HWA26-WM33. It contains no team name, member name, institution name, personal email, personal photograph, personal social account, local Windows username, personal filesystem path, password, JWT token or private key. Repository paths are relative. Screenshots were captured from the running application and contain no personal desktop context. The PDF/DOCX author metadata is the team code. Third-party references and software licenses remain attributed.", 10)
    p = doc.add_paragraph()
    add_inline(p, "**Status vocabulary.** VERIFIED means a real source path, test, artifact or rechecked calculation supports the criterion. SUPPORTED BY STORED EVIDENCE means implementation and stored artifacts support the claim but an external or host-specific check was not repeated. PARTIAL means a named sub-scope remains incomplete. The status is not a subjective score. The requirement matrix in Chapter 24 and the root EVIDENCE.md preserve the same vocabulary.", 10)
    p = doc.add_paragraph()
    add_inline(p, "**Reproduction.** The release baseline for this report is Git commit 6abe55b (tag phase2-final). The complete local verification command and the 50-signal reproduction commands are in Chapters 21 and 23. The final four-to-six-minute demo video and requirement-level video timestamps are pending; no timestamp is invented.", 10)
    doc.add_page_break()

    # ---------------- TOC (manual, clickable; page numbers filled by PDF pass)
    toc_title = doc.add_paragraph()
    toc_title.paragraph_format.space_before = Pt(2)
    r = toc_title.add_run("Table of Contents"); r.font.name = "Segoe UI"; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = NAVY
    toc_title.paragraph_format.space_after = Pt(10)
    for idx, (level, title, _) in enumerate(HEADINGS, start=1):
        if level not in (1, 2):
            continue
        p = doc.add_paragraph(style="TOC 1" if level == 1 else "TOC 2")
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.7), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        anchor = f"_Toc_{idx}"
        add_hyperlink(p, title, anchor, bold=(level == 1))
        p.add_run("\t")
        page = page_map.get(title, "00")
        r = p.add_run(str(page)); r.font.name = "Segoe UI"; r.font.size = Pt(9 if level == 1 else 8.5); r.font.color.rgb = DARK
    doc.add_page_break()

    # ---------------- list of figures
    t = doc.add_paragraph()
    r = t.add_run("List of Figures"); r.font.name = "Segoe UI"; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = NAVY
    t.paragraph_format.space_after = Pt(8)
    for key in FIG_KEYS:
        d = FIG_DATA[key]
        p = doc.add_paragraph(style="List Paragraph")
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.7), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        add_inline(p, f"Figure {FIG_NUM[key]} — {d['caption']}", size=8.5, color=DARK)
        p.add_run("\t")
        r = p.add_run(str(fig_pages.get(key, "00"))); r.font.name = "Segoe UI"; r.font.size = Pt(8.5)
    doc.add_page_break()

    # ---------------- list of tables
    t = doc.add_paragraph()
    r = t.add_run("List of Tables"); r.font.name = "Segoe UI"; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = NAVY
    t.paragraph_format.space_after = Pt(8)
    for key in TAB_KEYS:
        d = TAB_DATA[key]
        p = doc.add_paragraph(style="List Paragraph")
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.7), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        add_inline(p, f"Table {TAB_NUM[key]} — {d['caption']}", size=8.5, color=DARK)
        p.add_run("\t")
        r = p.add_run(str(tab_pages.get(key, "00"))); r.font.name = "Segoe UI"; r.font.size = Pt(8.5)

    # ---------------- body
    heading_idx = 0
    for block in BLOCKS:
        btype = block["type"]
        if btype == "heading":
            level = block["level"]
            title = block["text"]
            heading_idx += 1
            anchor = f"_Toc_{heading_idx}"
            p = doc.add_heading(title, level=level)
            if level == 1:
                p.paragraph_format.page_break_before = True
            add_bookmark(p, anchor, heading_idx)
        elif btype == "paragraph":
            p = doc.add_paragraph()
            add_inline(p, replace_tokens(block["text"], page_map, fig_pages, tab_pages), 10)
        elif btype == "bullets":
            for item in block["items"]:
                p = doc.add_paragraph(style="List Bullet")
                add_inline(p, replace_tokens(item, page_map, fig_pages, tab_pages), 10)
        elif btype == "numbered":
            for item in block["items"]:
                p = doc.add_paragraph(style="List Number")
                add_inline(p, replace_tokens(item, page_map, fig_pages, tab_pages), 10)
        elif btype == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(.5)
            add_inline(p, replace_tokens(block["text"], page_map, fig_pages, tab_pages), 10, color=GREY, italic=True)
        elif btype == "code":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(.4)
            r = p.add_run(block["text"]); r.font.name = "Consolas"; r.font.size = Pt(8.5); r.font.color.rgb = NAVY
        elif btype == "figure":
            add_picture(doc, block["key"], FIG_DATA[block["key"]]["caption"])
        elif btype == "table":
            add_table_block(doc, block, page_map, fig_pages, tab_pages)
        elif btype == "pagebreak":
            doc.add_page_break()

    props = doc.core_properties
    props.title = "ASTRA — Phase 2 Technical Documentation"
    props.subject = "HWA26-WM33 — Autonomous Signal Triage, Recovery & Analysis"
    props.author = "HWA26-WM33"
    props.last_modified_by = "HWA26-WM33"
    props.keywords = "ASTRA, HWA26-WM33, RF, SDR, DSP, machine learning, CRC, SigMF, accessibility"
    props.comments = "Final Phase 2 technical documentation and evidence. Anonymous team code metadata."
    doc.save(DOCX)


def convert() -> PdfReader:
    # Convert into a private directory and copy; writing directly over the
    # root PDF can trip LibreOffice's overwrite path.
    raw = ROOT / ".cache" / "final_pdf"
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / PDF.name
    if target.exists():
        target.unlink()
    subprocess.run([str(SOFFICE), "--headless", "--norestore", "--convert-to", "pdf", "--outdir", str(raw), str(DOCX)],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    import time
    for _ in range(60):
        if target.exists() and target.stat().st_size > 1000:
            break
        time.sleep(.5)
    if not target.exists():
        raise RuntimeError("PDF conversion did not produce HWA26-WM33_docs.pdf")
    shutil.copyfile(target, PDF)
    return PdfReader(str(PDF))


def flatten_outline(reader: PdfReader, items=None) -> List[Tuple[str, int]]:
    if items is None:
        items = reader.outline
    out = []
    for item in items:
        if hasattr(item, "title"):
            try:
                page = reader.get_destination_page_number(item) + 1
            except Exception:
                page = 0
            out.append((item.title, page))
        else:
            out.extend(flatten_outline(reader, item))
    return out


def build_maps(reader: PdfReader):
    page_map = {}
    for title, page in flatten_outline(reader):
        page_map.setdefault(title, page)
    texts = []
    for page in reader.pages:
        try: texts.append(page.extract_text() or "")
        except Exception: texts.append("")
    fig_pages = {}
    for key, n in FIG_NUM.items():
        hits = [i + 1 for i, t in enumerate(texts) if f"Figure {n} —" in t]
        if hits: fig_pages[key] = hits[-1]
    tab_pages = {}
    for key, n in TAB_NUM.items():
        hits = [i + 1 for i, t in enumerate(texts) if f"Table {n} —" in t]
        if hits: tab_pages[key] = hits[-1]
    return page_map, fig_pages, tab_pages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--map-only", action="store_true")
    args = parser.parse_args()
    parse_source()
    all_text = "\n".join(str(b) for b in BLOCKS)
    for key in re.findall(r"\[\[FIGNUM:([^\]]+)\]\]", all_text):
        if key not in FIG_NUM:
            raise KeyError(f"missing figure {key}")
    maps_path = ROOT / ".cache" / "page_map.json"
    if args.map_only:
        reader = PdfReader(str(PDF))
        page_map, fig_pages, tab_pages = build_maps(reader)
        maps_path.write_text(json.dumps({
            "pages": len(reader.pages), "headings": page_map, "figures": fig_pages, "tables": tab_pages,
            "figure_count": len(FIG_KEYS), "table_count": len(TAB_KEYS),
        }, indent=2), encoding="utf-8")
        print("mapped pages", len(reader.pages), "outline", len(page_map), "figp", len(fig_pages), "tabp", len(tab_pages))
        return
    if maps_path.exists():
        data = json.loads(maps_path.read_text(encoding="utf-8"))
        page_map = data.get("headings", {})
        fig_pages = data.get("figures", {})
        tab_pages = data.get("tables", {})
    else:
        page_map, fig_pages, tab_pages = {}, {}, {}
    build(page_map, fig_pages, tab_pages)
    print("built", DOCX, "headings", len(HEADINGS), "figures", len(FIG_KEYS), "tables", len(TAB_KEYS))
    if not args.build_only:
        print("Conversion is performed by the Windows shell loop; use --build-only then convert and --map-only.")


if __name__ == "__main__":
    main()
