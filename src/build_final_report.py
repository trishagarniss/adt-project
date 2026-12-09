"""Membangun Laporan Lengkap Proyek Akhir ADT (Klasik vs Machine Learning) DOCX & PDF.

Membaca seluruh hasil eksperimen terverifikasi dari:
- outputs/proyek_akhir/results_proyek_akhir.json
- outputs/proyek_akhir/tables/tab00..tab10
- outputs/proyek_akhir/figures/fig01..fig08
- outputs/figures/fig01_data_break.png
- data/raw/ & data/processed/
- notebooks/03_proyek_akhir_klasik_vs_ml.ipynb (untuk Lampiran B)

Menghasilkan:
- outputs/proyek_akhir/Laporan_Akhir_PM25_Surakarta.docx
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import nbformat
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "proyek_akhir"
TAB = OUT / "tables"
FIG = OUT / "figures"
FIG_BREAK = ROOT / "outputs" / "figures" / "fig01_data_break.png"
LOGO_PATH = ROOT / "assets" / "logo_uns.png"
NB_PATH = ROOT / "notebooks" / "03_proyek_akhir_klasik_vs_ml.ipynb"
DOCX_PATH = OUT / "Laporan_Akhir_PM25_Surakarta.docx"

TNR = "Times New Roman"
BLACK = RGBColor(0, 0, 0)
HEADER_FILL = "D9E2F3"
BEST_FILL = "E8F4EA"
ACCESS_DATE = "29 Oktober 2026"

# Identitas final 5 anggota sesuai konfirmasi kelompok (urutan resmi)
MEMBERS = [
    ("Trisha Garnis Wahningyun", "L0224012"),
    ("Raihan Ade Alfattah", "L0224019"),
    ("Kunto Rossindu Hidayattullah", "L0224020"),
    ("Michael Christian Shan Geraldo", "L0224035"),
    ("Maulana Naufal Habibie", "L0224051"),
]

# Rekomendasi draf peran (menunggu konfirmasi final kelompok)
DRAFT_ROLES = [
    ("Trisha Garnis Wahningyun", "L0224012", "[TBD — Draf: Akuisisi data Open-Meteo, kontrol homogenitas PM10/PM2,5, koordinasi]"),
    ("Raihan Ade Alfattah", "L0224019", "[TBD — Draf: Integrasi pipeline ML Ridge/XGBoost, uji DM, dan finalisasi]"),
    ("Kunto Rossindu Hidayattullah", "L0224020", "[TBD — Draf: Eksplorasi blok latih, dekomposisi harmonik/STL, uji ADF/KPSS]"),
    ("Michael Christian Shan Geraldo", "L0224035", "[TBD — Draf: Rekayasa fitur kausal, uji anti-kebocoran, evaluasi multi-step 12w]"),
    ("Maulana Naufal Habibie", "L0224051", "[TBD — Draf: Pemodelan klasik ETS/ARIMA/SARIMA, ablasi, dan diagnostik residual]"),
]

TABLES = 0
FIGURES = 0
GDOCS_OPS: list[dict] | None = None
GDOCS_IMGS: list[dict] | None = None


def _parse_rich_runs(text: str, font_size: float = 12.0) -> list[dict]:
    clean = text.replace("`", "")
    pattern = r"(\*\*.*?\*\*|(?<!\w)\*(?!\s)[^*\n]+?(?<!\s)\*(?!\w))"
    runs = []
    for tok in re.split(pattern, clean):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            runs.append({
                "text": tok[2:-2].replace("*", ""),
                "bold": True, "italic": False,
                "font_family": TNR, "font_size": font_size, "text_color": "#000000",
            })
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            runs.append({
                "text": tok[1:-1],
                "bold": False, "italic": True,
                "font_family": TNR, "font_size": font_size, "text_color": "#000000",
            })
        else:
            runs.append({
                "text": tok,
                "bold": False, "italic": False,
                "font_family": TNR, "font_size": font_size, "text_color": "#000000",
            })
    return runs


def page_break(doc: Document, record_gdocs: bool = True) -> None:
    doc.add_page_break()
    if GDOCS_OPS is not None and record_gdocs:
        GDOCS_OPS.append({"op": "page-break"})


def load_json() -> dict:
    return json.loads((OUT / "results_proyek_akhir.json").read_text(encoding="utf-8"))


def read_tab(name: str) -> pd.DataFrame:
    return pd.read_csv(TAB / name)


def num(val, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{v:.{digits}f}".replace(".", ",")


def num4(val) -> str:
    return num(val, 4)


def num2(val) -> str:
    return num(val, 2)


def pval(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    v = float(val)
    if v < 0.001:
        return "<0,001"
    return f"{v:.4f}".replace(".", ",")


def tgl(iso_str: str) -> str:
    return pd.to_datetime(iso_str).strftime("%d-%m-%Y")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cant_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_cell_margins(table, top=45, bottom=45, left=65, right=65) -> None:
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for tag, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tbl_pr.append(mar)


def add_page_number_footer(section) -> None:
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = TNR
    run.font.size = Pt(10)

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def setup_document() -> Document:
    doc = Document()
    doc.core_properties.title = "Laporan Proyek Akhir ADT: Peramalan Klasik vs Machine Learning PM2.5 Surakarta"
    doc.core_properties.subject = "Analisis Data Timeseries (12023130325)"
    doc.core_properties.author = "Kelompok Proyek Akhir ADT Prodi Sains Data UNS"
    doc.core_properties.keywords = "PM2.5, SARIMA, Ridge, Random Forest, XGBoost, rolling-origin, Diebold-Mariano"

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(3.0)
    sec.bottom_margin = Cm(3.0)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(3.0)
    add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = TNR
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(4)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), TNR)

    for name, size, before, after in (
        ("Heading 1", 14, 10, 4),
        ("Heading 2", 13, 8, 2),
        ("Heading 3", 12, 6, 2),
    ):
        st = doc.styles[name]
        st.font.name = TNR
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = BLACK
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.line_spacing = 1.5
        st.paragraph_format.keep_with_next = True

    code_st = doc.styles.add_style("KodeLaporan", 1)
    code_st.font.name = "Consolas"
    code_st.font.size = Pt(7.5)
    code_st.paragraph_format.line_spacing = 1.0
    code_st.paragraph_format.space_before = Pt(0)
    code_st.paragraph_format.space_after = Pt(0)

    return doc


def add_rich(paragraph, text: str) -> None:
    """Mendukung **tebal** dan *miring* (tanpa nested markup dan aman dari K*/M*)."""
    clean = text.replace("`", "")
    pattern = r"(\*\*.*?\*\*|(?<!\w)\*(?!\s)[^*\n]+?(?<!\s)\*(?!\w))"
    tokens = re.split(pattern, clean)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = paragraph.add_run(tok[2:-2].replace("*", ""))
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            r = paragraph.add_run(tok[1:-1])
            r.italic = True
        else:
            paragraph.add_run(tok)


def body(
    doc: Document,
    text: str,
    first_line: bool = True,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_after: float = 2.5,
) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.first_line_indent = Cm(1.0) if first_line else Cm(0)
    if align is not None:
        p.alignment = align
    add_rich(p, text)
    if GDOCS_OPS is not None:
        g_align = "JUSTIFIED" if align == WD_ALIGN_PARAGRAPH.JUSTIFY else ("CENTER" if align == WD_ALIGN_PARAGRAPH.CENTER else "START")
        GDOCS_OPS.append({
            "op": "rich-text",
            "alignment": g_align,
            "line_spacing": 150,
            "space_below": space_after,
            "indent_first_line": 28.35 if first_line else 0,
            "indent_start": 0,
            "runs": _parse_rich_runs(text, font_size=12.0),
        })


def bullet(doc: Document, text: str, space_after: float = 1.5, line_spacing: float = 1.5) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_after = Pt(space_after)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich(p, text)
    if GDOCS_OPS is not None:
        GDOCS_OPS.append({
            "op": "rich-text",
            "bullet_preset": "BULLET_DISC_CIRCLE_SQUARE",
            "alignment": "JUSTIFIED",
            "line_spacing": int(round(line_spacing * 100)),
            "space_below": space_after,
            "runs": _parse_rich_runs(text, font_size=12.0),
        })


def formula_box(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.font.name = TNR
    r.font.size = Pt(11.5)
    r.italic = True
    if GDOCS_OPS is not None:
        GDOCS_OPS.append({
            "op": "append",
            "text": text,
            "font_family": TNR,
            "font_size": 11.5,
            "bold": False,
            "italic": True,
            "text_color": "#000000",
            "alignment": "CENTER",
            "line_spacing": 130,
            "space_above": 4,
            "space_below": 6,
        })


def heading(doc: Document, text: str, level: int, center: bool = False) -> None:
    p = doc.add_paragraph(style=f"Heading {level}")
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(text)
    if GDOCS_OPS is not None:
        GDOCS_OPS.append({
            "op": "heading",
            "text": text,
            "level": str(level),
            "font_family": TNR,
            "font_size": {1: 14, 2: 13, 3: 12}[level],
            "bold": True,
            "italic": False,
            "text_color": "#000000",
            "alignment": "CENTER" if center else "START",
            "space_above": {1: 12, 2: 8, 3: 6}[level],
            "space_below": {1: 4, 2: 3, 3: 2}[level],
            "line_spacing": 150,
        })


def next_caption(doc: Document, text: str, kind: str = "Tabel") -> int:
    global TABLES, FIGURES
    if kind == "Tabel":
        TABLES += 1
        number = TABLES
    else:
        FIGURES += 1
        number = FIGURES
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    cap_txt = f"{kind} {number}. {text}"
    r = p.add_run(cap_txt)
    r.font.name = TNR
    r.font.size = Pt(10.0)
    r.bold = True
    if GDOCS_OPS is not None:
        GDOCS_OPS.append({
            "op": "append",
            "text": cap_txt,
            "font_family": TNR,
            "font_size": 10.0,
            "bold": True,
            "italic": False,
            "text_color": "#000000",
            "alignment": "CENTER",
            "line_spacing": 115,
            "space_above": 4,
            "space_below": 2,
        })
    return number


def source_line(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_before = Pt(1.5)
    p.paragraph_format.space_after = Pt(5)
    src_txt = f"Sumber: {text}"
    r = p.add_run(src_txt)
    r.font.name = TNR
    r.font.size = Pt(9.0)
    r.italic = True
    if GDOCS_OPS is not None:
        GDOCS_OPS.append({
            "op": "append",
            "text": src_txt,
            "font_family": TNR,
            "font_size": 9.0,
            "bold": False,
            "italic": True,
            "text_color": "#000000",
            "alignment": "START",
            "line_spacing": 115,
            "space_above": 2,
            "space_below": 5,
        })


def add_table(
    doc: Document,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    src_text: str,
    widths: list[float] | None = None,
    font_size: float = 9.0,
    left_cols: set[int] | None = None,
    bold_rows: set[int] | None = None,
) -> int:
    tbl_no = next_caption(doc, title, "Tabel")
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_cell_margins(table)

    hrow = table.rows[0]
    set_repeat_header(hrow)
    set_cant_split(hrow)
    for i, htxt in enumerate(headers):
        cell = hrow.cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(htxt))
        r.font.name = TNR
        r.font.size = Pt(font_size)
        r.bold = True
        set_cell_shading(cell, HEADER_FILL)
        if widths:
            cell.width = Cm(widths[i])

    for r_idx, row_vals in enumerate(rows):
        row = table.add_row()
        set_cant_split(row)
        is_best_row = bool(bold_rows and r_idx in bold_rows)
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (left_cols and c_idx in left_cols) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.1
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            txt = str(val)
            cell_bold = False
            if txt.startswith("**") and txt.endswith("**") and len(txt) > 4:
                txt = txt[2:-2]
                cell_bold = True
            r = p.add_run(txt)
            r.font.name = TNR
            r.font.size = Pt(font_size)
            if is_best_row or cell_bold:
                r.bold = True
            if is_best_row:
                set_cell_shading(cell, BEST_FILL)
            if widths:
                cell.width = Cm(widths[c_idx])

    source_line(doc, src_text)
    if GDOCS_OPS is not None:
        g_rows = [list(headers)]
        g_bold = [[True] * len(headers)]
        g_colors = [[""] * len(headers)]
        g_aligns = [["CENTER"] * len(headers)]
        for r_idx, row_vals in enumerate(rows):
            is_best = bool(bold_rows and r_idx in bold_rows)
            clean_r, b_r, c_r, a_r = [], [], [], []
            for c_idx, val in enumerate(row_vals):
                txt = str(val)
                cb = False
                if txt.startswith("**") and txt.endswith("**") and len(txt) > 4:
                    txt = txt[2:-2]
                    cb = True
                clean_r.append(txt)
                b_r.append(bool(is_best or cb))
                c_r.append(f"#{BEST_FILL}" if is_best else "")
                a_r.append("START" if (left_cols and c_idx in left_cols) else "CENTER")
            g_rows.append(clean_r)
            g_bold.append(b_r)
            g_colors.append(c_r)
            g_aligns.append(a_r)
        tbl_op = {
            "op": "insert-table",
            "table_data": g_rows,
            "table_header_bg_color": f"#{HEADER_FILL}",
            "table_header_text_color": "#000000",
            "table_header_bold": True,
            "table_font_family": TNR,
            "table_font_size": font_size,
            "table_cell_bold": g_bold,
            "table_cell_colors": g_colors,
            "table_cell_alignments": g_aligns,
            "table_border_color": "#000000",
            "table_border_width": 0.5,
        }
        if widths:
            tbl_op["table_col_widths"] = [round(w * 28.346, 1) for w in widths]
        src_op = GDOCS_OPS.pop()
        GDOCS_OPS.append(tbl_op)
        GDOCS_OPS.append(src_op)
    return tbl_no


def add_figure(
    doc: Document,
    path: Path,
    title: str,
    src_text: str,
    width_cm: float = 12.6,
) -> int:
    global FIGURES
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    if GDOCS_OPS is not None:
        next_no = FIGURES + 1
        token = f"[[IMG_PLACEHOLDER_{next_no}]]"
        GDOCS_OPS.append({
            "op": "append",
            "text": token,
            "font_family": TNR,
            "font_size": 10.0,
            "bold": False,
            "italic": False,
            "text_color": "#000000",
            "alignment": "CENTER",
            "line_spacing": 100,
            "space_above": 4,
            "space_below": 2,
        })
        if GDOCS_IMGS is not None:
            GDOCS_IMGS.append({
                "fig_no": next_no,
                "token": token,
                "path": str(path),
                "width_pt": round(width_cm * 28.346, 1),
            })
    fig_no = next_caption(doc, title, "Gambar")
    source_line(doc, src_text)
    return fig_no


# =====================================================================
# BAGIAN SAMPUL & RINGKASAN
# =====================================================================
def build_cover(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("LAPORAN PROJECT AKHIR")
    r.font.name = TNR
    r.font.size = Pt(14)
    r.bold = True

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.line_spacing = 1.35
    p2.paragraph_format.space_after = Pt(6)
    r2 = p2.add_run(
        "PERBANDINGAN MODEL PERAMALAN KLASIK DAN MACHINE LEARNING\n"
        "PADA DATA PM2,5 MINGGUAN KOTA SURAKARTA"
    )
    r2.font.name = TNR
    r2.font.size = Pt(14)
    r2.bold = True

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.line_spacing = 1.25
    p_sub.paragraph_format.space_after = Pt(10)
    r_sub = p_sub.add_run(
        "Uji Akurasi Bergulir SARIMA(2,0,0)(1,0,0)[52] vs Random Forest dan Ridge Regression "
        "(116 Minggu, 2022–2024)\n"
        "Mata Kuliah: Analisis Data Timeseries (12023130325) — 3 SKS, Semester 5"
    )
    r_sub.font.name = TNR
    r_sub.font.size = Pt(11.5)

    if LOGO_PATH.exists():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(12)
        p_logo.paragraph_format.space_after = Pt(14)
        p_logo.add_run().add_picture(str(LOGO_PATH), width=Cm(4.8))

    p_oleh = doc.add_paragraph()
    p_oleh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_oleh.paragraph_format.space_before = Pt(8)
    p_oleh.paragraph_format.space_after = Pt(4)
    ro = p_oleh.add_run("Disusun Oleh — Kelompok [TBD]:")
    ro.font.name = TNR
    ro.font.size = Pt(12)
    ro.bold = True

    for nama, nim in MEMBERS:
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pm.paragraph_format.line_spacing = 1.3
        pm.paragraph_format.space_after = Pt(2)
        rm = pm.add_run(f"{nama} ({nim})")
        rm.font.name = TNR
        rm.font.size = Pt(12)

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.line_spacing = 1.35
    p_inst.paragraph_format.space_before = Pt(28)
    p_inst.paragraph_format.space_after = Pt(0)
    ri = p_inst.add_run(
        "PROGRAM STUDI SAINS DATA\n"
        "FAKULTAS TEKNOLOGI INFORMASI DAN SAINS DATA\n"
        "UNIVERSITAS SEBELAS MARET\n"
        "2026"
    )
    ri.font.name = TNR
    ri.font.size = Pt(13)
    ri.bold = True

    page_break(doc, record_gdocs=False)


def build_ringkasan(doc: Document) -> None:
    heading(doc, "RINGKASAN", 1, center=True)
    ringkasan_text = (
        "Penelitian ini membandingkan kinerja model peramalan deret waktu klasik dan machine learning (ML) "
        "pada data konsentrasi PM2,5 mingguan Kota Surakarta dari Open-Meteo/CAMS EAC4 (diakses 29 Oktober 2026). "
        "Setelah mengeluarkan periode November 2024 ke atas akibat patahan rasio PM10/PM2,5, terbentuk seri homogen "
        "116 minggu (8 Agustus 2022–21 Oktober 2024) tanpa nilai hilang, yang dibagi berurutan menjadi Blok Latih (92), "
        "Blok Validasi (12), dan Blok Uji (12). Evaluasi menggunakan skema rolling-origin satu langkah ke depan dengan "
        "tiga model klasik (SES, ARIMA(1,0,1), SARIMA(2,0,0)(1,0,0)[52]), tiga model ML kausal (Ridge, Random Forest, XGBoost), "
        "serta dua pembanding wajib (Naif lag-1 dan Naif Musiman m=52). Hasil seleksi validasi mengunci K* = SARIMA(2,0,0)(1,0,0)[52] "
        "(RMSE = 5,408 µg/m³) dan M* = Random Forest (RMSE = 5,606 µg/m³). Pada Blok Uji, M1: Ridge bertarget selisih "
        "(fitur F3_lengkap, alpha = 10,0) meraih akurasi terbaik (RMSE = 4,515; MAE = 3,036; MASE lag-1 = 0,483; MAPE = 16,70%), "
        "unggul 16,8% terhadap Naif lag-1, sedangkan model pohon bertarget level terhambat penurunan level uji. Uji Diebold-Mariano "
        "antara K* dan M* belum signifikan (DM = 1,354; p = 0,2030) akibat kuasa uji rendah pada n = 12."
    )
    wc = len(ringkasan_text.split())
    assert wc <= 200, f"Ringkasan melebihi 200 kata ({wc} kata)!"
    body(doc, ringkasan_text, first_line=False, space_after=2.0)

    heading(doc, "SISTEMATIKA LAPORAN", 2, center=False)
    outline = [
        ("BAB 1. PENDAHULUAN", "Pemangku kepentingan, pertanyaan proyek, tujuan, dan manfaat"),
        ("BAB 2. DATA DAN EKSPLORASI", "Sumber, homogenitas, split 92|12|12, deskriptif, dekomposisi, ACF/PACF, ADF/KPSS"),
        ("BAB 3. METODE", "Model klasik (K1–K3), ML (M1–M3) & fitur kausal, rolling-origin, metrik, DM test"),
        ("BAB 4. HASIL", "4.1 Klasik; 4.2 ML; 4.3 Perbandingan & DM test; 4.4 Ramalan vs aktual"),
        ("BAB 5. PEMBAHASAN", "Bias–variansi, n=116, fitur, level shift, target diff vs level, RMSE vs MAE"),
        ("BAB 6. KESIMPULAN DAN SARAN", "Jawaban pertanyaan proyek, rekomendasi, keterbatasan, saran"),
        ("DAFTAR PUSTAKA & LAMPIRAN", "APA 7 serta Lampiran A (Peran), B (Kode), C (Keluaran), D (Pernyataan AI)"),
    ]
    for sec_name, desc in outline:
        bullet(doc, f"**{sec_name}:** {desc}.", space_after=0.0, line_spacing=1.15)

    page_break(doc, record_gdocs=True)


# =====================================================================
# BAB 1 — PENDAHULUAN
# =====================================================================
def build_bab1(doc: Document, res: dict) -> None:
    heading(doc, "BAB 1. PENDAHULUAN", 1, center=True)

    heading(doc, "1.1 Latar Belakang dan Pemangku Kepentingan", 2)
    body(
        doc,
        "Partikulat halus PM2,5 (diameter aerodinamis <= 2,5 mikrometer) dapat menembus saluran pernapasan dalam "
        "serta meningkatkan risiko infeksi saluran pernapasan akut (ISPA), penyakit kardiovaskular, dan kematian dini "
        "(Cohen et al., 2017). Sebagai pusat perdagangan dan koridor lalu lintas padat di Jawa Tengah, Kota Surakarta "
        "memerlukan pemantauan dan peramalan konsentrasi PM2,5 mingguan secara konsisten.",
    )
    body(
        doc,
        "Dua pemangku kepentingan bergantung pada prakiraan tersebut: **Dinas Lingkungan Hidup (DLH) Kota Surakarta** "
        "untuk menjadwalkan pengendalian emisi lalu lintas dan peringatan dini kualitas udara, serta **Dinas Kesehatan** "
        "untuk menyiapkan kesiapsiagaan layanan primer terhadap lonjakan ISPA dan memberi imbauan bagi kelompok rentan. "
        "Karena deret stasiun pemantau darat (*Air Quality Monitoring System*, AQMS) multi-tahun tidak tersedia terbuka, "
        "studi ini memanfaatkan data sekunder resmi grid reanalisis CAMS EAC4 melalui Open-Meteo Air Quality API "
        "(Copernicus Atmosphere Monitoring Service, 2024; Open-Meteo, 2026) pada rentang homogen 116 minggu (Agustus 2022–Oktober 2024).",
    )
    body(
        doc,
        "Dalam literatur peramalan, model statistik klasik (ETS, ARIMA, SARIMA) unggul pada sampel terbatas dan menyediakan "
        "interval prediksi parametrik (Box et al., 2015; Hyndman & Athanasopoulos, 2021), sedangkan model machine learning "
        "(Ridge, Random Forest, XGBoost) fleksibel memanfaatkan fitur lag bergulir dan peubah kalender (Breiman, 2001; Chen & Guestrin, 2016; "
        "Hoerl & Kennard, 1970). Namun pada seri pendek yang rentan mengalami *level shift*, keunggulan ML wajib diuji melalui protokol "
        "temporal bebas kebocoran data dengan pembanding naif.",
    )

    heading(doc, "1.2 Pertanyaan Proyek dan Tujuan Penelitian", 2)
    body(
        doc,
        "Pertanyaan utama proyek ini adalah: **apakah model machine learning (ML) lebih akurat daripada model klasik pada "
        "data PM2,5 mingguan Kota Surakarta ini, dan dalam kondisi seperti apa keunggulan atau keterbatasan tersebut muncul?** "
        "Untuk menjawabnya, penelitian menempuh empat tujuan utama:",
    )
    for t in (
        "Memvalidasi kelayakan dan homogenitas seri PM2,5 mingguan Surakarta (n = 116) dengan pembagian berurutan Latih (92) | Validasi (12) | Uji (12).",
        "Mengeksplorasi Blok Latih tanpa mengintip data validasi/uji melalui dekomposisi harmonik vs STL, ACF/PACF, serta uji stasioneritas ADF/KPSS.",
        "Menyetel dan mengunci tiga model klasik (K1–K3), tiga model ML (M1–M3) dengan fitur kausal (target level vs selisih), serta dua pembanding wajib hanya pada Blok Validasi.",
        "Mengevaluasi seluruh model pada Blok Uji yang dibuka sekali memakai *rolling-origin*, menguji signifikansi Diebold-Mariano, dan merumuskan keputusan operasional.",
    ):
        bullet(doc, t)

    heading(doc, "1.3 Manfaat Penelitian", 2)
    body(
        doc,
        "Penelitian ini memberi panduan praktis bagi DLH dan Dinas Kesehatan Kota Surakarta dalam memilih model prakiraan jangka "
        "pendek yang adaptif terhadap pergeseran rezim musiman, sekaligus menyajikan pembuktian metodologis mengenai audit kebocoran "
        "fitur, ablasi asumsi stasioneritas SARIMAX, dan keterbatasan kuasa uji Diebold-Mariano pada sampel uji kecil (n = 12).",
    )


# =====================================================================
# BAB 2 — DATA DAN EKSPLORASI
# =====================================================================
def build_bab2(doc: Document, res: dict, raw_info: dict, ratios: pd.DataFrame) -> None:
    heading(doc, "BAB 2. DATA DAN EKSPLORASI", 1, center=True)

    heading(doc, "2.1 Sumber Data, Satuan, Kontrol Homogenitas, dan Kelayakan Panjang Seri", 2)
    body(
        doc,
        "Target penelitian adalah deret univariat konsentrasi rata-rata mingguan PM2,5 (µg/m³) pada koordinat Kota Surakarta "
        "(-7,5545° LS; 110,8060° BT; grid API 7,60° LS, 110,80° BT; zona waktu Asia/Jakarta). Data mentah jam-jaman diunduh "
        f"pada {ACCESS_DATE} dari Open-Meteo Air Quality API (https://open-meteo.com/en/docs/air-quality-api) yang mendistribusikan "
        "keluaran grid reanalisis atmosfer global CAMS EAC4 (https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4). "
        "Data CAMS merepresentasikan model grid atmosfer, bukan instrumen AQMS darat. Agregasi ke rata-rata mingguan penuh setiap "
        "hari Senin (168 jam/minggu) dilakukan langsung oleh tim penulis.",
    )
    body(
        doc,
        f"Dari {raw_info['n_raw']:,}".replace(",", ".")
        + f" jam mentah (1 Agu 2022–28 Okt 2026), terdapat {raw_info['n_valid']:,}".replace(",", ".")
        + f" jam valid dan {raw_info['n_miss']} jam hilang yang seluruhnya berada di 1–4 Agustus 2022 sebelum minggu pertama dimulai. "
        f"Audit rasio PM10/PM2,5 bulanan mendeteksi patahan struktural sejak November 2024 (Lampiran C, Gambar 9): pada {raw_info['n_pre']} "
        f"bulan pra-patahan rata-rata rasio adalah {num(raw_info['mean_pre'], 3)} (SD {num(raw_info['sd_pre'], 3)}), lalu pada "
        f"{raw_info['n_post']} bulan pasca-patahan jatuh ke {num(raw_info['mean_post'], 3)} (SD {num(raw_info['sd_post'], 3)}). Periode "
        "mulai November 2024 dikeluarkan sehingga terbentuk seri homogen `pm25_surakarta_weekly_model.csv` tepat **116 minggu lengkap** "
        "(8 Agustus 2022–21 Oktober 2024, frekuensi `7D`, cakupan 100%, nol duplikasi, nol nilai hilang; Tabel 1). Karena versi bulanan "
        f"`pm25_surakarta_monthly_model.csv` hanya memuat {raw_info['n_monthly']} bulan (< syarat 60 titik bulanan), seri mingguan 116 titik "
        "dipilih dan memenuhi ketentuan minimum >= 104 pengamatan.",
    )

    tab1_rows = [[r["Pemeriksaan"], r["Hasil"], r["Status"]] for r in res["data_validation"]]
    tab1_rows.insert(
        1,
        ["Kontrol homogenitas PM10/PM2,5", f"Pra-patahan 27 bln (rasio {num(raw_info['mean_pre'],3)}) vs pasca 24 bln ({num(raw_info['mean_post'],3)})", "PASS"],
    )
    add_table(
        doc,
        "Validasi dataset, kontrol homogenitas CAMS, dan kelayakan seri pemodelan",
        ["Aspek Pemeriksaan", "Hasil Aktual", "Status"],
        tab1_rows,
        "Open-Meteo/CAMS EAC4 (diakses 29 Oktober 2026), tab00_data_validation.csv & pm25_pm10_monthly.csv.",
        widths=[5.5, 7.7, 1.8],
        font_size=9.0,
        left_cols={0, 1},
    )

    heading(doc, "2.2 Pembagian Waktu Berurutan dan Eksplorasi Blok Latih (Tanpa Peeking)", 2)
    body(
        doc,
        "Untuk menjamin validitas metodologi tanpa kebocoran informasi masa depan, 116 observasi dibagi secara kronologis "
        "ketat tanpa pengacakan menjadi tiga blok: **Blok Latih** 92 minggu (`2022-08-08` s.d. `2024-05-06`, indeks `0..91`), "
        "**Blok Validasi** 12 minggu (`2024-05-13` s.d. `2024-07-29`, indeks `92..103`), dan **Blok Uji** 12 minggu terakhir "
        "(`2024-08-05` s.d. `2024-10-21`, indeks `104..115`). Panjang Blok Validasi dan Blok Uji masing-masing 12 minggu "
        "(melebihi batas minimum mingguan >= 8 titik). Sesuai disiplin pra-pembukaan uji (*no exploratory peeking*), tahap "
        "eksplorasi awal pada Bab 2 hanya menghitung statistik deskriptif, batas pencilan, dekomposisi, ACF/PACF, serta uji "
        "stasioneritas murni pada **Blok Latih (n = 92)**, sedangkan gambaran visual pembagian waktu ditunjukkan pada Gambar 1.",
    )

    add_figure(
        doc,
        FIG / "fig01_series_split.png",
        "Deret waktu PM2,5 mingguan Kota Surakarta dan pembagian Blok Latih (92) | Validasi (12) | Uji (12)",
        "Open-Meteo / CAMS EAC4 (diakses 29 Oktober 2026), fig01_series_split.png.",
        width_cm=10.8,
    )

    dt = res["descriptive_train"][0]
    add_table(
        doc,
        "Statistik deskriptif dan pemeriksaan pencilan murni pada Blok Latih (n = 92, pra-buka uji)",
        ["Statistik Blok Latih (0:92)", "Nilai", "Keterangan / Batas Latih"],
        [
            ["Periode pengamatan", f"{tgl(dt['Mulai'])} s.d. {tgl(dt['Akhir'])}", "n = 92 minggu penuh (1,77 siklus tahunan)"],
            ["Rata-rata / Simpangan baku", f"{num2(dt['Mean'])} / {num2(dt['SD'])} µg/m³", "Variabilitas moderat (CV = 0,353)"],
            ["Minimum / Maksimum", f"{num2(dt['Min'])} / {num2(dt['Max'])} µg/m³", "Seluruh nilai > 0 (layak MAPE)"],
            ["Kuartil (Q1 / Median / Q3)", f"{num2(dt['Q1'])} / {num2(dt['Median'])} / {num2(dt['Q3'])} µg/m³", f"Skewness = {num(dt['Skewness'], 3)} (condong kanan ringan)"],
            ["Batas pencilan IQR (1,5×IQR)", f"[{num2(dt['Batas_IQR_Bawah'])}; {num2(dt['Batas_IQR_Atas'])}] µg/m³", f"Pencilan IQR = {dt['Pencilan_IQR_Latih']}; Pencilan |z| > 3 = {dt['Pencilan_Z3_Latih']}"],
        ],
        "Hasil pengolahan penulis (tab00b_descriptive_train.csv). Statistik Validasi & Uji dilaporkan pasca-penguncian pada Tabel 12.",
        widths=[4.8, 5.2, 5.0],
        font_size=9.0,
        left_cols={0, 2},
    )

    body(
        doc,
        f"Berdasarkan Tabel 2, rata-rata konsentrasi PM2,5 Blok Latih berada pada {num2(dt['Mean'])} µg/m³ dengan median "
        f"{num2(dt['Median'])} µg/m³ dan simpangan baku {num2(dt['SD'])} µg/m³. Seluruh observasi Blok Latih bernilai positif "
        f"dengan rentang {num2(dt['Min'])} hingga {num2(dt['Max'])} µg/m³, berada sepenuhnya di dalam pagar IQR latih "
        f"[{num2(dt['Batas_IQR_Bawah'])}; {num2(dt['Batas_IQR_Atas'])}] µg/m³ maupun batas z-score |z| <= 3 sehingga tidak "
        "ada pencilan ekstrem yang perlu diimputasi. Terlihat pula pada Gambar 1 bahwa puncak polusi tertinggi Blok Latih "
        "terjadi pada awal tahun 2023 dan awal 2024 (sekitar musim hujan menuju peralihan) serta puncak sekunder pada Oktober 2023.",
    )

    heading(doc, "2.3 Perbaikan Dekomposisi Musiman (Harmonik vs STL) dan Analisis ACF/PACF", 2)
    body(
        doc,
        "Penyelidikan teknis pada Tahap 1 menemukan kelemahan serius apabila dekomposisi STL (*Seasonal and Trend decomposition "
        "using Loess*; Cleveland et al., 1990) diterapkan secara naif pada deret mingguan berperiode s = 52 dengan panjang Blok "
        "Latih hanya n = 92 (kurang dari 2s = 104). Pada pengaturan bawaan (`seasonal=7, seasonal_deg=1`), *cycle-subseries* untuk "
        "minggu kalender ke-1 hingga ke-52 hanya memiliki paling banyak 1 atau 2 titik observasi. Akibatnya, pencocokan linear lokal "
        "berderajat satu menginterpolasi dua titik secara eksak sehingga menghasilkan **86 dari 92 residual bernilai nol artifisial** "
        "(|residual| < 10⁻⁶) dan melambungkan kekuatan musiman semu menjadi F_S = 0,936 (Tabel 3).",
    )

    tab3_rows = []
    for r in res["decomposition_comparison"]:
        p_ef = "Adaptif (Loess)" if pd.isna(r["Param_Efektif"]) else str(int(r["Param_Efektif"]))
        row = [
            r["Metode_Dekomposisi"],
            p_ef,
            num(r["F_T"], 3),
            num(r["F_S"], 3),
            num2(r["SD_Residu"]),
            str(int(r["N_Residu_Nol_1e6"])),
            r["Evaluasi_Metodologis"],
        ]
        tab3_rows.append(row)
    add_table(
        doc,
        "Perbandingan metodologis metode dekomposisi pada Blok Latih (n = 92, s = 52)",
        ["Metode Dekomposisi", "Param.", "F_T", "F_S", "SD Res.", "Nol (<1e-6)", "Evaluasi Metodologis"],
        tab3_rows,
        "Hasil pengolahan penulis (tab00c_decomposition_comparison.csv).",
        widths=[4.2, 1.4, 1.1, 1.1, 1.3, 1.4, 4.5],
        font_size=8.3,
        left_cols={0, 6},
        bold_rows={3},
    )

    body(
        doc,
        "Pengujian alternatif `STL Modifikasi (seasonal=13, seasonal_deg=0)` berhasil menghilangkan residual nol persis "
        "(Nol = 0, SD residual = 5,03 µg/m³), namun 12 subseries mingguan tunggal (indeks `40..51`) masih rentan terserap komponen "
        "musiman karena hanya memiliki satu amatan pada n = 92. Oleh karena itu, dekomposisi utama ditetapkan menggunakan "
        "**Harmonik Fourier K=2 + Tren Linier** (6 parameter untuk 92 amatan, R² = 0,442, tanpa residual nol buatan), sementara "
        "tambahan K=3 hanya memberi kenaikan R² marginal (+0,014). Dekomposisi harmonik terpilih menunjukkan komponen tren "
        "lemah (F_T = 0,088) dan komponen musiman tahunan moderat (F_S = 0,474) seperti divisualisasikan pada Gambar 2.",
    )

    add_figure(
        doc,
        FIG / "fig02_stl_decomposition.png",
        "Dekomposisi Blok Latih (n = 92): Harmonik Fourier K=2 + Tren Linier vs STL (seasonal=13, deg=0)",
        "Hasil pengolahan penulis (fig02_stl_decomposition.png).",
        width_cm=9.8,
    )

    body(
        doc,
        "Struktur autokorelasi Blok Latih diperiksa melalui korelogram ACF dan PACF level (n = 92) serta diferensiasi pertama "
        "Δy(t) (n = 91) pada Gambar 3. Pada level, ACF meluruh perlahan sementara PACF terpotong tajam sesudah lag 1 (r ≈ 0,50); "
        "pada Δy(t), ACF/PACF signifikan negatif pada lag 1–2 (−0,31 s.d. −0,38) lalu masuk ke pita 95%, mendukung kandidat "
        "ARIMA/SARIMA berorde rendah (p, q <= 2).",
    )

    add_figure(
        doc,
        FIG / "fig03_acf_pacf_train.png",
        "Fungsi Autokorelasi (ACF) dan Autokorelasi Parsial (PACF) Level serta Diferensiasi Pertama pada Blok Latih",
        "Hasil pengolahan penulis (fig03_acf_pacf_train.png).",
        width_cm=10.0,
    )

    heading(doc, "2.4 Uji Stasioneritas ADF dan KPSS pada Blok Latih", 2)
    body(
        doc,
        "Uji ADF dan KPSS dengan spesifikasi `[c]` (konstanta) serta `[ct]` (konstanta + tren) pada Blok Latih (0:92) dirangkum "
        "pada Tabel 4. Pada level dengan `[c]`, ADF menolak akar unit (p = 0,0380) dan KPSS gagal menolak stasioneritas (p >= 0,100), "
        "namun pada `[ct]` keduanya mengindikasikan ketidakstasioneran terhadap tren deterministik (ADF p = 0,1466; KPSS p = 0,0404). "
        "Setelah diferensiasi pertama Δy(t), ADF `[c]` dan `[ct]` menolak akar unit tegas (p < 0,001) dan KPSS `[c]` stasioner. "
        "Diferensiasi musiman Δ_52 y(t) memang stasioner tetapi memangkas sampel efektif tinggal 39–40 titik; karenanya baik "
        "kandidat **d = 0** maupun **d = 1** sama-sama diadu pada Blok Validasi dengan **D = 0**.",
    )

    stat_df = read_tab("tab01_stationarity.csv")
    tab4_rows = []
    for _, r in stat_df.iterrows():
        s_short = (
            r["Seri"]
            .replace("Diferensiasi pertama (Δy_t)", "Diff 1 (Δy_t)")
            .replace("Diferensiasi musiman (Δ_52 y_t, ref)", "Diff s=52 (ref)")
        )
        u_short = r["Uji"].replace(" (H0: unit root)", "").replace(" (H0: stasioner)", "")
        k_short = "Stasioner" if str(r["Kesimpulan_alpha_5pct"]).startswith("Stasioner") else "Non-stasioner"
        tab4_rows.append([
            s_short,
            u_short,
            num(r["Statistik"], 3),
            str(r["Batas_p"]).replace(".", ","),
            f"{int(r['Lag'])} / {int(r['n'])}",
            k_short,
        ])
    add_table(
        doc,
        "Hasil uji stasioneritas ADF dan KPSS ([c] dan [ct]) murni pada Blok Latih (0:92)",
        ["Bentuk Seri", "Uji & Spesifikasi", "Statistik", "p-value", "Lag / n", "Kesimpulan (α=5%)"],
        tab4_rows,
        "Hasil pengolahan penulis (tab01_stationarity.csv). Uji KPSS melaporkan p >= 0,100 pada nilai di atas batas tabel.",
        widths=[2.7, 4.3, 1.7, 1.8, 1.6, 2.9],
        font_size=8.0,
        left_cols={0, 1, 5},
    )


# =====================================================================
# BAB 3 — METODE
# =====================================================================
def build_bab3(doc: Document, res: dict) -> None:
    heading(doc, "BAB 3. METODE", 1, center=True)

    heading(doc, "3.1 Protokol Evaluasi Bergulir, Pembanding Wajib, dan Penguncian Model", 2)
    body(
        doc,
        "Seluruh delapan model—tiga model klasik (K1–K3), tiga ML (M1–M3), serta dua pembanding wajib (B1–B2)—dievaluasi "
        "memakai protokol identik **expanding-window rolling-origin satu langkah ke depan (1-step-ahead)** (Hyndman & Athanasopoulos, "
        "2021). Pada Blok Validasi (t = 92..103) maupun Blok Uji (t = 104..115), untuk meramalkan titik y(t), setiap model dilatih "
        "ulang hanya memakai riwayat 0..t−1 lalu meramal ŷ(t|t−1). Seluruh orde, fitur, target (level vs selisih), dan "
        "hiperparameter **dikunci (Model Lock)** murni berdasarkan RMSE validasi sebelum Blok Uji dibuka sekali. Sebagai uji "
        "tambahan tanpa pembaruan mingguan, dijalankan pula prakiraan **multi-step 12 minggu** dari asal tunggal akhir validasi "
        "(29 Juli 2024). Pembanding wajib meliputi **B1: Naif (lag-1)** (ŷ(t) = y(t − 1)) dan **B2: Naif Musiman (m = 52)** (ŷ(t) = y(t − 52)).",
    )

    heading(doc, "3.2 Model Peramalan Klasik (K1, K2, K3) dan Kriteria Estimasi", 2)
    body(
        doc,
        "Tiga keluarga model klasik dibandingkan pada Blok Validasi (Box et al., 2015; Shumway & Stoffer, 2017):",
    )
    bullet(
        doc,
        "**K1 — Exponential Smoothing (ETS):** Menguji SES (`l(t) = α y(t) + (1−α) l(t−1)`), Holt tren aditif, dan Damped Holt. "
        "Holt-Winters musiman (m = 52) tidak dipakai karena statsmodels mensyaratkan >= 2m = 104 amatan (melebihi Blok Latih n = 92).",
    )
    bullet(
        doc,
        "**K2 — ARIMA(p, d, q):** Menguji 12 kandidat orde rendah sesuai ACF/PACF, meliputi 5 model `d = 0` dengan konstanta "
        "(`(1,0,0), (2,0,0), (0,0,1), (1,0,1), (2,0,1)`) dan 7 model `d = 1` tanpa konstanta (`(1,1,0), (2,1,0), (0,1,1), (1,1,1), (2,1,1), (1,1,2), (1,1,3)`).",
    )
    bullet(
        doc,
        "**K3 — SARIMA(p, d, q)(P, D, Q)[52]:** Menguji 7 kandidat dengan `P = 1, D = 0, Q = 0` pada d ∈ {0, 1} untuk menangkap efek tahunan tanpa membakar 52 observasi lewat D = 1. "
        "Rumus umum: φ_p(B) Φ_P(B^52) (1 − B)^d (1 − B^52)^D y_t = c + θ_q(B) Θ_Q(B^52) ε_t.",
    )
    body(
        doc,
        "**Keputusan Estimasi (`enforce_stationarity` & Keterbandingan AIC):** Audit Tahap 2 membuktikan bahwa `enforce_stationarity=False` "
        "pada SARIMA m=52 membakar 53–55 dari 92 titik (`n_eff = 37–39`), menghasilkan AIC latih semu ~226–242 yang tidak sebanding dengan ARIMA. "
        "Karena itu seluruh model K2 dan K3 diestimasi dengan **`enforce_stationarity=True, enforce_invertibility=True`** (`n_eff` penuh 91–92) "
        "disertai uji ablasi objektif `True` vs `False`. AICc/BIC hanya dibandingkan pada d dan `n_eff` sama (tidak lintas ETS vs ARIMA), sedangkan "
        "pemenang K1–K3 dipilih lewat RMSE validasi dengan syarat konvergen 12/12 dan lolos Ljung-Box white noise lag 20 (p > 0,05).",
    )

    heading(doc, "3.3 Rekayasa Fitur Kausal Tanpa Kebocoran dan Model Machine Learning (M1, M2, M3)", 2)
    body(
        doc,
        "Untuk pemodelan Machine Learning, seluruh prediktor pada titik waktu `t` dibentuk hanya menggunakan informasi historis hingga "
        "`t−1` dan fitur kalender deterministik yang diketahui sebelum periode terjadi (Tabel 5). Agar tidak terjadi ketimpangan "
        "jumlah baris awal antara set fitur jendela 4 minggu vs 8 minggu, diterapkan indeks awal seragam `MIN_WARMUP = 8`, sehingga "
        "seluruh model ML menerima jumlah baris latih persis sama pada tiap jendela (`84` baris untuk t = 92 hingga `95` baris untuk "
        "t = 103 di validasi; `96` hingga `107` baris di blok uji).",
    )

    tab5_rows = [[r["Fitur"], r["Definisi"], r["Jenis"], r["Maks_Waktu_Dipakai"]] for r in res["data_validation"][:0]]
    feat_df = read_tab("tab04_ml_features.csv")
    tab5_rows = [[r["Fitur"], r["Definisi"], r["Jenis"], r["Maks_Waktu_Dipakai"]] for _, r in feat_df.iterrows()]
    add_table(
        doc,
        "Daftar fitur kausal bebas kebocoran waktu untuk pemodelan Machine Learning (M1–M3)",
        ["Nama Fitur", "Definisi Matematis", "Kategori", "Batas Waktu Informasi"],
        tab5_rows,
        "Hasil rancangan penulis (tab04_ml_features.csv). Set fitur: F1_ringkas (6 fitur), F2_kalender (9 fitur), F3_lengkap (11 fitur).",
        widths=[3.7, 5.2, 3.2, 2.9],
        font_size=8.8,
        left_cols={0, 1},
    )

    body(
        doc,
        "Tiga kelompok himpunan fitur diuji berpasangan: **F1_ringkas** (`lag_1..4, roll_mean_4, roll_std_4`, 6 fitur), **F2_kalender** "
        "(9 fitur, menambah `roll_mean_8, week_sin, week_cos`), dan **F3_lengkap** (seluruh 11 fitur termasuk `diff_1` dan `roll_std_8`). "
        "Di samping itu, sesuai panduan proyek untuk deret dengan pergeseran atau tren lokal, setiap model disetel pada dua formulasi target: "
        "**Target Level** yang memprediksi langsung y(t) dan **Target Selisih** yang memprediksi perubahan Δy(t) = y(t) − y(t−1) lalu "
        "direkonstruksi secara kausal sebagai ŷ(t) = y(t−1) + Δŷ(t).",
    )
    body(
        doc,
        "Untuk menjamin ketiadaan kebocoran data (*zero leakage*), mekanisme `prepare_ml_slices` memotong seri secara struktural "
        "(`series.iloc[:t+1]` dengan menutupi `y[t] = NaN`) sebelum menghitung fitur dan menyetel `StandardScaler` hanya di dalam "
        "`Pipeline` pada data latih slice bersangkutan. Sebelum grid search dijalankan, dilakukan **uji mutasi anti-kebocoran terotomatisasi** "
        "pada t_probe = 95: seluruh nilai aktual `series[95:]` diubah menjadi `+9999,0`, dan kode memverifikasi dengan `assert` bahwa vektor "
        "fitur `X[95]` maupun keluaran `Pipeline(StandardScaler(), Ridge(10.0))` tetap **identik hingga enam desimal (26,687350 == 26,687350)**. "
        "Kandidat *Random K-Fold*, *random train-test split*, maupun *OOB error* dilarang keras.",
    )
    body(
        doc,
        "Tiga model ML yang dipertandingkan (memenuhi syarat minimal satu model berbasis pohon) menggunakan grid penyetelan **faktorial "
        "penuh yang seimbang di seluruh kombinasi fitur × target** (total **762 konfigurasi** pada validasi):",
    )
    bullet(
        doc,
        "**M1 — Ridge Regression (ML Linear Terregularisasi L2):** Meminimalkan kerugian Σ(y_i − X_i β)² + α||β||²₂ di dalam `Pipeline(StandardScaler(), Ridge(alpha))` (Hoerl & Kennard, 1970). Diuji 7 nilai regularisasi `α ∈ {0,1; 1,0; 5,0; 10,0; 30,0; 100,0; 300,0}` × 3 set fitur × 2 target = **42 konfigurasi**.",
    )
    bullet(
        doc,
        "**M2 — Random Forest Regressor (Wajib Berbasis Pohon):** Ansambel bagging pohon keputusan nonlinier dengan `RANDOM_SEED = 42` dan `n_jobs = 1` demi reproduksibilitas deterministik absolut (Breiman, 2001). Grid faktorial penuh menguji `max_depth ∈ {2, 3, 5, None}` × `min_samples_leaf ∈ {2, 4, 6}` × `max_features ∈ {'sqrt', 1.0}` × `n_estimators ∈ {100, 200}` × 3 set fitur × 2 target = **288 konfigurasi**.",
    )
    bullet(
        doc,
        "**M3 — XGBoost Regressor (Gradient Boosting Pohon):** Ansambel boosting aditif dengan regularisasi L2 eksplisit (`reg_lambda`) untuk menekan variansi pada sampel pendek (Chen & Guestrin, 2016). Grid faktorial penuh menguji `learning_rate ∈ {0,01; 0,03; 0,05; 0,1}` × `max_depth ∈ {2, 3, 4}` × `n_estimators ∈ {40, 80, 120}` × `reg_lambda ∈ {1,0; 5,0}` (dengan `subsample = 0,8, colsample_bytree = 0,8, n_jobs = 1`) × 3 set fitur × 2 target = **432 konfigurasi**. Model jaringan saraf seperti LSTM sengaja **tidak dipilih** karena jumlah baris efektif latih (84–95 pengamatan) berada jauh di bawah rekomendasi praktis (~200 titik atau lebih) sehingga sangat rentan *overfitting* dan ketidakstabilan optimasi.",
    )

    heading(doc, "3.4 Metrik Evaluasi, Diagnostik Residual, dan Uji Diebold-Mariano", 2)
    body(
        doc,
        "Kualitas prediksi diukur oleh RMSE sebagai kriteria pemeringkatan utama, didampingi MAE, MASE (Hyndman & Koehler, 2006), "
        "dan MAPE (valid secara numerik karena seluruh nilai deret >= 9,69 µg/m³ >> 0). Skala penyebut MASE dihitung murni dari "
        "rata-rata galat absolut in-sample pembanding naif pada histori sebelum blok evaluasi (nilai MASE < 1 berarti rata-rata galat "
        "model lebih kecil daripada metode naif):",
    )
    formula_box(
        doc,
        "RMSE = sqrt((1/n) Σ e_t²);   MAE = (1/n) Σ |e_t|;   MASE_lag1 = MAE / mean(|y_i − y_{i−1}|);   e_t = y_t − ŷ_t",
    )
    body(
        doc,
        "Pada data pra-uji (`n = 104`), kecukupan model klasik terpilih (K1, K2, K3) diperiksa dengan uji Ljung-Box Q pada lag 10 "
        "dan 20 menggunakan penyesuaian derajat bebas parameter ARMA `model_df = p + q + P + Q` (sehingga derajat bebas uji adalah "
        "`m − model_df`), normalitas Jarque-Bera dan Shapiro-Wilk, homoskedastisitas ARCH-LM 5 lag, serta jarak akar polinomial "
        "AR/MA minimum dari lingkaran satuan (`> 1,0` menandakan stasioner/invertibel). Selanjutnya, untuk menguji signifikansi "
        "perbedaan akurasi pada 12 minggu uji antara pemenang validasi klasik (K*) dan pemenang validasi ML (M*), diterapkan **uji "
        "Diebold-Mariano (DM)** dua sisi memakai selisih kerugian kuadratik d(t) = e_1(t)² − e_2(t)² (utama) maupun kerugian "
        "absolut |e_1(t)| − |e_2(t)| (uji ketahanan), dengan statistik DM = d̄ / sqrt(s²_d / n) dibandingkan terhadap distribusi "
        "Student-*t* (df = n − 1 = 11) agar koreksi sampel kecil lebih konservatif (Diebold & Mariano, 1995). Konvensi tanda "
        "d_t = L(e_Model1) − L(e_Model2) membuat DM > 0 berarti galat Model 1 lebih besar (Model 2 lebih akurat). Perlu ditekankan "
        "secara jujur bahwa pada ukuran sampel uji n = 12, **kuasa statistik (statistical power) uji DM rendah**; nilai p >= 0,05 "
        "berarti bukti selisih akurasi belum signifikan secara statistik, dan **tidak boleh disimpulkan kedua model setara**.",
    )


# =====================================================================
# BAB 4 — HASIL
# =====================================================================
def build_bab4(doc: Document, res: dict) -> None:
    heading(doc, "BAB 4. HASIL", 1, center=True)

    # 4.1 MODEL KLASIK
    heading(doc, "4.1 Model Klasik: Seleksi Validasi, Ablasi Stationarity, dan Diagnostik Residual", 2)
    body(
        doc,
        "Sebanyak 22 kandidat klasik (3 ETS, 12 ARIMA, dan 7 SARIMA dengan `enforce_stationarity=True, enforce_invertibility=True`) "
        "bersama 2 pembanding wajib dievaluasi pada 12 minggu validasi (`2024-05-13` s.d. `2024-07-29`). Tabel 6 merangkum "
        "peringkat kandidat terbaik dari tiap keluarga klasik beserta pembandingnya (rekap penuh 24 baris tersedia pada Lampiran C, Tabel 16). "
        "Seluruh keluarga klasik yang lolos uji autokorelasi residual mampu mengalahkan `Naif (lag-1)` (RMSE = 7,1460 µg/m³) maupun "
        "`Naif Musiman (m=52)` (RMSE = 7,9469 µg/m³).",
    )

    tab2_df = read_tab("tab02_classical_validation.csv")
    # Pilih representasi ringkas top kandidat tiap kelompok + benchmark (8 baris terpenting)
    picks = [
        "SARIMA(2, 0, 0)(1, 0, 0)[52]",
        "SARIMA(1, 0, 1)(1, 0, 0)[52]",
        "SARIMA(0, 1, 1)(1, 0, 0)[52]",
        "ARIMA(1, 0, 1)",
        "ARIMA(2, 0, 0)",
        "SES",
        "Naif (lag-1)",
        "Naif Musiman (m=52)",
    ]
    sub_tab2 = tab2_df[tab2_df["Model"].isin(picks)].copy()
    tab6_rows = []
    for _, r in sub_tab2.iterrows():
        d_s = "—" if pd.isna(r["d_latih"]) else str(int(r["d_latih"]))
        wn = "—" if pd.isna(r["Lolos_WN_5pct"]) else ("Ya" if r["Lolos_WN_5pct"] == 1.0 else "Tidak")
        tab6_rows.append([
            r["Kelompok"],
            r["Model"],
            d_s,
            num2(r["AICc_latih"]),
            f"{r['Konvergen_Val']} ({wn})",
            num4(r["RMSE"]),
            num4(r["MAE"]),
            num(r["MAPE"], 2) + "%",
        ])
    add_table(
        doc,
        "Performa kandidat klasik representatif dan pembanding wajib pada Blok Validasi (1-langkah, n = 12)",
        ["Kelompok", "Model", "d", "AICc Latih", "Konv. (WN 5%)", "RMSE Val", "MAE Val", "MAPE Val"],
        tab6_rows,
        "Hasil pengolahan penulis (tab02_classical_validation.csv). AICc hanya sebanding antar baris berorde d & n_eff sama; selengkapnya di Tabel 17.",
        widths=[1.9, 3.6, 0.6, 1.5, 2.1, 1.8, 1.8, 1.7],
        font_size=8.0,
        left_cols={0, 1},
        bold_rows={0},
    )

    body(
        doc,
        "Pemenang tervalidasi tiap keluarga klasik berdasarkan RMSE validasi terendah (serta syarat konvergen 12/12 dan lolos Ljung-Box "
        "lag-20 p > 0,05 pada latih) adalah: **K1: SES** (`RMSE = 6,0829` µg/m³, unggul tipis dari Damped Holt `6,0842` dan Holt "
        "`6,1317`); **K2: ARIMA(1, 0, 1)** (`RMSE = 5,8342` µg/m³, p_LB20 = 0,3315, paling akurat di antara 12 spesifikasi ARIMA); serta "
        "**K3: SARIMA(2, 0, 0)(1, 0, 0)[52]** (`RMSE = 5,4083` µg/m³, p_LB20 = 0,1373). Pada validasi, K3 bukan hanya unggul di kelasnya "
        "melainkan menempati peringkat pertama seluruh model klasik (`K*`). Perhatikan pula pada blok ARIMA bahwa `ARIMA(1, 1, 2)` "
        "(AICc d=1 = 626,13) tidak langsung diperbandingkan AICc-nya dengan `ARIMA(1, 0, 1)` (AICc d=0 = 635,01) karena perbedaan orde "
        "diferensiasi; keputusan pemilihan dilakukan secara seragam lewat akurasi out-of-sample validasi.",
    )
    body(
        doc,
        "Tabel 7 menyajikan bukti uji ablasi objektif pengaruh `enforce_stationarity=True` vs `False` pada ke-7 kandidat SARIMA. "
        "Terlihat jelas bahwa pada `enforce_stationarity=False`, inisialisasi kondisional membuang 53–55 dari 92 amatan latih (`n_eff` "
        "hanya tinggal 37–39), menghasilkan AIC semu ~226–242, menurunkan koefisien musiman `ar.S.L52` menuju nol (0,004–0,063 dengan "
        "p > 0,48), memperburuk RMSE validasi hingga 6,05–7,56 µg/m³, dan menyebabkan 5 dari 7 model gagal lolos white noise Ljung-Box. "
        "Sebaliknya, dengan `enforce_stationarity=True`, seluruh 91–92 titik dimanfaatkan, 6 dari 7 model lolos white noise (p > 0,08), "
        "akar AR terjaga di luar lingkaran satuan (`Min Root AR = 1,032–1,070`), dan RMSE validasi membaik drastis menjadi 5,4083 µg/m³.",
    )

    tab2b_df = read_tab("tab02b_sarima_stationarity_ablation.csv")
    tab7_rows = []
    for mdl, grp in tab2b_df.groupby("Model", sort=False):
        r_t = grp[grp["enforce_stationarity"] == True].iloc[0]
        r_f = grp[grp["enforce_stationarity"] == False].iloc[0]
        wn_t = "Ya" if bool(r_t["Lolos_WN_5pct"]) else "Tdk"
        wn_f = "Ya" if bool(r_f["Lolos_WN_5pct"]) else "Tdk"
        tab7_rows.append([
            mdl,
            f"{int(r_t['n_eff_latih'])} | {int(r_f['n_eff_latih'])}",
            f"{num2(r_t['AIC_latih'])} | {num2(r_f['AIC_latih'])}",
            f"{wn_t} ({num(r_t['LB20_p_latih'],2)}) | {wn_f} ({num(r_f['LB20_p_latih'],2)})",
            f"{num(r_t['ar_S_L52'],3)} | {num(r_f['ar_S_L52'],3)}",
            f"{num4(r_t['RMSE'])} | {num4(r_f['RMSE'])}",
        ])
    add_table(
        doc,
        "Uji ablasi SARIMA berpasangan: enforce_stationarity=True (T) vs False (F) pada Blok Latih & Validasi",
        ["Model SARIMA", "n_eff (T | F)", "AIC Latih (T | F)", "WN LB20 p (T | F)", "ar.S.L52 (T | F)", "RMSE Val (T | F)"],
        tab7_rows,
        "Hasil pengolahan penulis (tab02b_sarima_stationarity_ablation.csv). Baris tebal adalah K* terpilih (T vs F).",
        widths=[3.6, 1.7, 2.3, 3.0, 2.1, 2.3],
        font_size=7.9,
        left_cols={0},
        bold_rows={5},
    )

    body(
        doc,
        "Ketika ketiga pemenang keluarga klasik (K1, K2, K3) diestimasi ulang pada keseluruhan data pra-uji (`0:104`, n = 104) "
        "untuk pemeriksaan parameter dan diagnostik residual (Tabel 8 dan Gambar 4; rincian standar error, z-statistik, dan interval "
        "kepercayaan 95% dimuat pada Lampiran C, Tabel 17), seluruh model konvergen dan memenuhi syarat white noise Ljung-Box pada lag 10 "
        "maupun lag 20 (K1 p = 0,5341; K2 df=2 p = 0,3863; K3 df=3 p = 0,1582) serta lolos normalitas Jarque-Bera (p = 0,146–0,734) "
        "maupun Shapiro-Wilk (p = 0,107–0,473). Meski demikian, uji ARCH-LM 5 lag menolak homoskedastisitas pada ketiga model "
        "(K1 p = 0,0150; K2 p = 0,0075; K3 p = 0,0103), tampak dari klaster volatilitas residual awal 2023 pada Gambar 4. Selain itu, "
        "pada K3: SARIMA(2,0,0)(1,0,0)[52], koefisien musiman tahunan `ar.S.L52 = 0,2436` (SE = 0,1531; z = 1,591; p = 0,1116) serta "
        "`ar.L2 = 0,1067` (p = 0,2433) belum signifikan pada taraf 5% akibat panjang data pra-uji hanya tepat dua siklus tahunan.",
    )

    tab3_df = read_tab("tab03_classical_params_diag.csv")
    tab8_rows = []
    for _, r in tab3_df.iterrows():
        ar_r = "—" if pd.isna(r["Min_Root_AR"]) else num(r["Min_Root_AR"], 3)
        tab8_rows.append([
            r["Model"],
            f"{int(r['n_resid'])} (df={int(r['model_df'])})",
            ar_r,
            r["Parameter_Utama"],
            pval(r["LB20_p"]),
            pval(r["JB_p"]),
            pval(r["ARCH5_p"]),
        ])
    add_table(
        doc,
        "Diagnostik residual dan akar stasioneritas model klasik terpilih pada data Pra-uji (n = 104)",
        ["Model", "n_res (df)", "Min Root AR", "Ringkasan Estimasi Parameter", "LB20 p", "JB p", "ARCH5 p"],
        tab8_rows,
        "Hasil pengolahan penulis (tab03_classical_params_diag.csv). Detail SE, z-stat, p-value, & CI 95% ada di Tabel 17.",
        widths=[2.8, 1.5, 1.4, 5.2, 1.3, 1.3, 1.5],
        font_size=8.1,
        left_cols={0, 3},
    )

    add_figure(
        doc,
        FIG / "fig04_classical_residuals.png",
        "Diagnostik residual (deret residual, ACF residual, dan QQ-Plot normal) model klasik terpilih pada Pra-uji",
        "Hasil pengolahan penulis (fig04_classical_residuals.png).",
        width_cm=10.0,
    )

    # 4.2 MODEL MACHINE LEARNING
    heading(doc, "4.2 Model Machine Learning: Penyetelan 762 Konfigurasi, Target Level vs Selisih, dan Fitur Penting", 2)
    body(
        doc,
        "Penyetelan grid faktorial penuh dilakukan secara seragam pada 762 konfigurasi (42 Ridge, 288 Random Forest, dan 432 XGBoost) "
        "di Blok Validasi menggunakan irisan latih seragam `MIN_WARMUP = 8`. Tabel 9 dan Gambar 5 menampilkan kontras mencolok antara "
        "paradigma linear terregularisasi dan model ansambel pohon dalam merespons formulasi target.",
    )

    tab6_df = read_tab("tab06_ml_target_comparison.csv")
    tab9_rows = []
    for _, r in tab6_df.iterrows():
        tab9_rows.append([
            r["Model"],
            r["Target"],
            r["FeatureSet"],
            r["Params"],
            num4(r["RMSE"]),
            num4(r["MAE"]),
            num4(r["MASE_lag1"]),
            num2(r["MAPE"]) + "%",
        ])
    add_table(
        doc,
        "Perbandingan kinerja terbaik Target Level vs Target Selisih model Machine Learning pada Validasi (762 kombinasi)",
        ["Model ML", "Target", "Set Fitur", "Hiperparameter Terbaik Validasi", "RMSE Val", "MAE Val", "MASE (1)", "MAPE"],
        tab9_rows,
        "Hasil pengolahan penulis (tab06_ml_target_comparison.csv & tab05_ml_validation_grid.csv). Tebal menandai pemenang M* pada validasi.",
        widths=[2.1, 1.35, 1.75, 4.3, 1.35, 1.35, 1.4, 1.4],
        font_size=8.0,
        left_cols={0, 2, 3},
        bold_rows={2},
    )

    body(
        doc,
        "Pada **M1: Ridge Regression**, formulasi **target selisih (`diff`)** pada himpunan fitur `F3_lengkap` dengan penalti kuat `alpha = 10,0` "
        "mencatat RMSE validasi lebih rendah (`5,7067` µg/m³) dibanding target level (`5,7243` µg/m³ pada `F2_kalender, alpha = 30,0`), "
        "sekaligus menghasilkan MAE paling kecil di antara seluruh model pada blok validasi (`4,2763` µg/m³; MAPE `15,99%`). Sebaliknya, "
        "kedua model berbasis pohon memperlihatkan perbedaan tajam antar-target: karena rata-rata Blok Validasi (`25,49` µg/m³) masih berada "
        "di rentang yang mirip Blok Latih (`24,50` µg/m³), **target level** unggul jauh atas target selisih pada validasi—baik untuk **M2: Random "
        "Forest** (`RMSE = 5,6058` vs `6,8100` µg/m³; `max_depth=3, n_estimators=100, min_samples_leaf=2, max_features='sqrt'`, fitur `F2_kalender`) "
        "maupun **M3: XGBoost** (`RMSE = 5,7890` vs `6,9211` µg/m³; `learning_rate=0,03, max_depth=3, n_estimators=40, reg_lambda=5,0`, fitur "
        "`F2_kalender`). Gambar 5 menunjukkan bahwa penyetelan optimal selalu berada pada kedalaman pohon dangkal (`max_depth = 3`) dan "
        "regularisasi kuat guna menekan variansi prediksi pada sampel latih berukuran 84–95 baris.",
    )

    add_figure(
        doc,
        FIG / "fig05_ml_validation_curves.png",
        "Kurva penyetelan hiperparameter (Ridge, Random Forest, XGBoost) dan perbandingan target Level vs Selisih pada Validasi",
        "Hasil pengolahan penulis (fig05_ml_validation_curves.png).",
        width_cm=10.0,
    )

    imp_df = read_tab("tab06b_ml_feature_importance.csv")
    top3_imp = []
    for mdl in ("M1: Ridge", "M2: Random Forest", "M3: XGBoost"):
        sub = imp_df[imp_df["Model"] == mdl].head(3)
        for rank_i, (_, r) in enumerate(sub.iterrows(), start=1):
            top3_imp.append([
                mdl,
                f"#{rank_i}",
                r["Fitur"],
                num4(r["Nilai_Mentah"]),
                num4(r["Kepentingan_Relatif"]),
                r["Metrik_Penting"],
            ])
    add_table(
        doc,
        "Tiga fitur terpenting tiap model Machine Learning pada data Pra-uji (0:104, sebelum blok uji)",
        ["Model", "Peringkat", "Fitur", "Nilai Mentah", "Skor Relatif", "Metode Pengukuran"],
        top3_imp,
        "Hasil pengolahan penulis (tab06b_ml_feature_importance.csv). Rekap lengkap 29 skor fitur tersedia pada Tabel 19.",
        widths=[2.4, 1.65, 2.2, 2.0, 2.0, 4.75],
        font_size=8.4,
        left_cols={0, 2, 5},
    )

    body(
        doc,
        "Ekstraksi interpretabilitas fitur pada Pra-uji (Tabel 10) menegaskan struktur sinyal yang ditangkap ketiga algoritma: pada "
        "**M1: Ridge** (target `diff`), tiga pendorong teratas adalah `lag_1` (`−3,6340`, bobot relatif `23,99%`, menggambarkan efek koreksi "
        "balik mingguan *mean reversion* jangka pendek), fitur musiman kalender `week_sin` (`+3,2030`, `21,14%`), serta `diff_1` "
        "(`−1,8827`, `12,43%`). Pada **M2: Random Forest** (`30,32%` MDI) dan **M3: XGBoost** (`41,48%` Gain), fitur siklikal tahunan "
        "`week_sin` menduduki posisi nomor satu, disusul `lag_1` dan `roll_mean_4`. Ketergantungan tinggi model pohon terhadap `week_sin` "
        "dan rata-rata bergulir berbasis level inilah yang kelak berperan penting ketika menghadapi pergeseran level di Blok Uji.",
    )

    # 4.3 PERBANDINGAN DAN DM TEST
    heading(doc, "4.3 Penguncian Model, Perbandingan Blok Uji, dan Uji Diebold-Mariano", 2)
    body(
        doc,
        "Mengikuti aturan protokol eksperimen, seluruh 8 kandidat (3 klasik, 3 ML, dan 2 pembanding wajib) **dikunci secara resmi** "
        "berdasarkan peringkat Blok Validasi sebelum Blok Uji dibuka untuk pertama kali (Tabel 11). Dua model pemenang blok validasi yang "
        "dikunci untuk hipotesis utama uji Diebold-Mariano adalah **K* = K3: SARIMA(2, 0, 0)(1, 0, 0)[52]** (`RMSE Val = 5,4083` µg/m³) "
        "melawan **M* = M2: Random Forest** (`RMSE Val = 5,6058` µg/m³).",
    )

    locked_df = read_tab("tab07_locked_models.csv")
    tab11_rows = []
    for _, r in locked_df.iterrows():
        tab11_rows.append([
            str(int(r["Peringkat_Validasi"])),
            r["Kode"],
            r["Model"],
            r["Spesifikasi_Terkunci"],
            num4(r["RMSE"]),
            num4(r["MAE"]),
            num4(r["MASE_lag1"]),
        ])
    add_table(
        doc,
        "Daftar delapan model terkunci berdasarkan peringkat Blok Validasi (sebelum Blok Uji dibuka)",
        ["Rank Val", "Kode", "Model", "Spesifikasi Terkunci", "RMSE Val", "MAE Val", "MASE (lag-1)"],
        tab11_rows,
        "Hasil pengolahan penulis (tab07_locked_models.csv). Pasangan DM utama terkunci: K* (Kode K3) vs M* (Kode M2).",
        widths=[1.1, 1.0, 3.2, 5.5, 1.4, 1.4, 1.4],
        font_size=8.0,
        left_cols={2, 3},
        bold_rows={0, 1},
    )

    desc_all = read_tab("tab08b_descriptive_all_blocks.csv")
    tab12_rows = []
    for _, r in desc_all.iterrows():
        tab12_rows.append([
            r["Blok"],
            str(int(r["n"])),
            f"{tgl(r['Mulai'])} s.d. {tgl(r['Akhir'])}",
            num2(r["Mean"]),
            num2(r["SD"]),
            num2(r["Min"]),
            num2(r["Median"]),
            num2(r["Max"]),
            f"{int(r['Pencilan_IQR_Train'])} / {int(r['Pencilan_Z3_Train'])}",
        ])
    add_table(
        doc,
        "Statistik deskriptif pasca-penguncian seluruh blok waktu (Latih, Validasi, Uji, Pra-uji, Total)",
        ["Blok Waktu", "n", "Periode", "Mean", "SD", "Min", "Median", "Max", "Outlier"],
        tab12_rows,
        "Hasil pengolahan penulis (tab08b_descriptive_all_blocks.csv). Batas pencilan tetap mengacu pada Blok Latih saja.",
        widths=[2.6, 0.8, 3.15, 1.2, 1.1, 1.2, 1.3, 1.2, 1.45],
        font_size=8.0,
        left_cols={0},
        bold_rows={2},
    )

    body(
        doc,
        "Saat Blok Uji dibuka satu kali, statistik deskriptif pasca-penguncian pada Tabel 12 mengungkap adanya **pergeseran level distribusi "
        "(*level shift*) yang tajam**: apabila Blok Latih (mean `24,50` µg/m³) dan Blok Validasi (mean `25,49` µg/m³) berada pada rezim tinggi "
        "yang hampir identik, maka Blok Uji turun drastis menjadi rata-rata **`16,88` µg/m³** (median `15,99`, simpangan baku `4,83`), turun "
        "`7,62` µg/m³ dibanding blok latih dengan satu lonjakan tajam sesaat di minggu `2024-09-23` sebesar `30,72` µg/m³. Kinerja kedelapan "
        "model terkunci pada evaluasi *rolling-origin* 1-langkah di Blok Uji (`n = 12`, seluruh model parametrik konvergen `12/12`) "
        "disajikan pada Tabel 13.",
    )

    test_df = read_tab("tab08_test_comparison.csv")
    best_rmse = test_df["Uji_RMSE"].min()
    best_mae = test_df["Uji_MAE"].min()
    best_mase1 = test_df["Uji_MASE_lag1"].min()
    best_mase52 = test_df["Uji_MASE_s52"].min()
    best_mape = test_df["Uji_MAPE"].min()
    tab13_rows = []
    for _, r in test_df.iterrows():
        def fmt_b(v, target, fn):
            s = fn(v)
            return f"**{s}**" if abs(float(v) - float(target)) < 1e-9 else s
        tab13_rows.append([
            r["Kode"],
            r["Model"],
            str(int(r["Peringkat_Val"])),
            num4(r["Val_RMSE"]),
            r["Konvergen_Uji"],
            fmt_b(r["Uji_RMSE"], best_rmse, num4),
            fmt_b(r["Uji_MAE"], best_mae, num4),
            fmt_b(r["Uji_MASE_lag1"], best_mase1, num4),
            fmt_b(r["Uji_MASE_s52"], best_mase52, num4),
            fmt_b(r["Uji_MAPE"], best_mape, lambda x: num2(x) + "%"),
        ])
    add_table(
        doc,
        "Perbandingan kinerja delapan model terkunci pada Blok Uji (rolling-origin 1-langkah, n = 12)",
        ["Kode", "Model", "Rk Val", "RMSE Val", "Konv.", "RMSE Uji", "MAE Uji", "MASE (1)", "MASE (52)", "MAPE Uji"],
        tab13_rows,
        "Hasil pengolahan penulis (tab08_test_comparison.csv). Nilai terbaik per metrik dan baris pemenang dicetak tebal.",
        widths=[0.95, 3.05, 0.85, 1.45, 1.1, 1.5, 1.5, 1.5, 1.55, 1.55],
        font_size=7.9,
        left_cols={1},
        bold_rows={0},
    )

    body(
        doc,
        "Tabel 13 menunjukkan pembalikan peringkat yang sangat bermakna dibanding peringkat validasi: **M1: Ridge** (`F3_lengkap`, target "
        "`diff`, `alpha = 10,0`, sebelumnya peringkat #3 di validasi) melesat menjadi juara mutlak pada seluruh metrik evaluasi uji "
        "(**RMSE = 4,5149 µg/m³**, **MAE = 3,0359 µg/m³**, **MASE lag-1 = 0,4835**, **MASE s=52 = 0,3913**, **MAPE = 16,70%**), menurunkan "
        "RMSE sebesar `16,8%` dibandingkan pembanding `Naif (lag-1)` (`5,4275` µg/m³). Pemenang ML validasi **M2: Random Forest (`M*`)** "
        "menempati peringkat kedua RMSE (`4,9071` µg/m³), diikuti model klasik paling sederhana **K1: SES** (`5,2882` µg/m³) dan **Naif "
        "(lag-1)** (`5,4275` µg/m³). Sebaliknya, pemenang klasik validasi **K3: SARIMA(2, 0, 0)(1, 0, 0)[52] (`K*`)** merosot dari peringkat "
        "#1 validasi menjadi peringkat #6 di uji (`RMSE = 5,9023` µg/m³, lebih buruk daripada Naif), sedangkan **M3: XGBoost** target "
        "level jatuh ke peringkat #7 (`RMSE = 6,0945` µg/m³; `MAPE = 36,23%`) dan `Naif Musiman (m=52)` mencatat galat terburuk (`RMSE = 8,5851`).",
    )

    dm_df = read_tab("tab09_dm_test.csv")
    tab14_rows = []
    for _, r in dm_df.iterrows():
        tab14_rows.append([
            r["Pasangan_Uji"],
            r["Loss"],
            num4(r["Mean_Loss_Diff"]),
            num(r["AC1_Loss_Diff"], 3),
            num4(r["DM_stat"]),
            pval(r["p_value"]),
            r["Signifikan_5pct"],
        ])
    add_table(
        doc,
        "Hasil uji Diebold-Mariano dua sisi (df = 11) pada 12 titik galat Blok Uji",
        ["Pasangan Uji", "Loss", "Mean Diff", "AC1 Diff", "DM-stat", "p-value", "Signifikan (α=5%)"],
        tab14_rows,
        "Hasil pengolahan penulis (tab09_dm_test.csv). Konvensi d_t = L(e_Model1) − L(e_Model2); kuasa uji terbatas pada n = 12.",
        widths=[4.0, 1.3, 1.7, 1.4, 1.7, 1.7, 3.2],
        font_size=8.1,
        left_cols={0, 6},
    )

    body(
        doc,
        "Hasil uji Diebold-Mariano dua sisi pada Tabel 14 memperlihatkan bahwa pasangan utama terkunci **K* vs M*** (`SARIMA(2,0,0)(1,0,0)[52]` "
        "melawan `Random Forest`) memberikan `DM = 1,3536` (`p = 0,2030`) pada loss kuadratik dan `DM = 0,9799` (`p = 0,3482`) pada loss "
        "absolut; perbandingan antara model terbaik uji `M1: Ridge` vs `K*` mencatat `DM = −1,6038` (`p = 0,1371`), dan `M1: Ridge` vs `Naif "
        "(lag-1)` memberi `DM = −0,9572` (`p = 0,3590`). Dengan kata lain, seluruh uji statistik gagal menolak hipotesis nol kesamaan "
        "ekspektasi kerugian pada α = 5%. Memperhatikan ukuran blok uji yang hanya n = 12 (dan autokorelasi selisih kerugian kuadratik lag-1 "
        "`AC1 = 0,411` pada K* vs M*), kuasa uji berada pada tingkat rendah: **keunggulan numerik M1: Ridge maupun M* atas K* belum terbukti "
        "secara statistik formal, namun hal itu tidak membuktikan bahwa kedua model memiliki kemampuan prediktif yang setara.**",
    )

    # 4.4 RAMALAN VS AKTUAL
    heading(doc, "4.4 Ramalan versus Aktual (Rolling 1-Langkah dan Multi-Step 12 Minggu)", 2)
    body(
        doc,
        "Perbandingan lintasan peramalan 1-langkah seluruh 8 model terhadap nilai aktual Blok Uji disajikan pada Gambar 6, diikuti analisis "
        "kurva galat (`e_t = Aktual − Ramalan`) untuk Naif, K*, M*, dan M1: Ridge pada Gambar 7. Seluruh seri ramalan dibedakan melalui gaya "
        "garis maupun bentuk penanda agar tetap mudah ditelusuri pada cetakan hitam-putih.",
    )

    add_figure(
        doc,
        FIG / "fig06_test_actual_vs_forecast.png",
        "Perbandingan nilai aktual vs delapan ramalan 1-langkah ke depan pada Blok Uji (12 minggu)",
        "Hasil pengolahan penulis (fig06_test_actual_vs_forecast.png).",
        width_cm=10.8,
    )
    add_figure(
        doc,
        FIG / "fig07_test_error_analysis.png",
        "Pola galat peramalan (Aktual − Ramalan) Naif, K* SARIMA, M* Random Forest, dan M1: Ridge pada Blok Uji",
        "Hasil pengolahan penulis (fig07_test_error_analysis.png).",
        width_cm=10.8,
    )

    body(
        doc,
        "Gambar 6 dan Gambar 7 mengungkapkan dua pola galat kunci yang terverifikasi di data mingguan: **(1) Bias positif sistematis pada "
        "minggu-minggu awal dan akhir rezim rendah:** sepanjang Agustus–awal September serta pertengahan Oktober 2024 saat aktual berada di "
        "kisaran `11,23–16,90` µg/m³, `M3: XGBoost` terus-menerus memprediksi di kisaran `19,38–23,68` µg/m³ (misalnya pada `2024-08-26`, "
        "aktual `11,23` µg/m³ namun XGBoost meramal `23,38` µg/m³ dengan galat `−12,15`), dan `M2: Random Forest` berada di `17,35–20,45` "
        "µg/m³. **(2) Dinamika lonjakan dan efek gema musiman:** pada puncak ekstrem `2024-09-23` (`30,72` µg/m³), seluruh model terlambat "
        "merespons dengan galat positif `+8,23` (XGBoost) hingga `+14,77` µg/m³ (SES). Namun pada minggu berikutnya `2024-09-30` saat aktual "
        "turun drastis kembali ke `19,57` µg/m³, `Naif (lag-1)` memantul penuh ke `30,72` µg/m³ (galat `−11,15`), sedangkan `M1: Ridge` hanya "
        "naik moderat ke `23,03` µg/m³ (galat terkendali `−3,46`). Lebih lanjut, pada `2024-10-07` (`16,16` µg/m³) dan `2024-10-14` (`16,90`), "
        "`K3: SARIMA(2,0,0)(1,0,0)[52]` meramal terlalu tinggi ke `25,84` µg/m³ (galat `−9,68`) dan `21,00` µg/m³ akibat tarikan puncak "
        "52 minggu silam (Oktober 2023 yang mencapai >30 µg/m³) melalui koefisien `ar.S.L52`.",
    )

    ms_df = read_tab("tab10_multistep_12w.csv")
    ms_best_rmse = ms_df["RMSE"].min()
    ms_best_mae = ms_df["MAE"].min()
    ms_best_m1 = ms_df["MASE_lag1"].min()
    ms_best_m52 = ms_df["MASE_s52"].min()
    ms_best_mape = ms_df["MAPE"].min()
    tab15_rows = []
    for _, r in ms_df.iterrows():
        def fmt_ms(v, t, fn):
            s = fn(v)
            return f"**{s}**" if abs(float(v) - float(t)) < 1e-9 else s
        tab15_rows.append([
            r["Model"],
            fmt_ms(r["RMSE"], ms_best_rmse, num4),
            fmt_ms(r["MAE"], ms_best_mae, num4),
            fmt_ms(r["MASE_lag1"], ms_best_m1, num4),
            fmt_ms(r["MASE_s52"], ms_best_m52, num4),
            fmt_ms(r["MAPE"], ms_best_mape, lambda x: num2(x) + "%"),
        ])
    add_table(
        doc,
        "Evaluasi tambahan peramalan rekursif multi-step 12 minggu dari satu titik asal tunggal (29 Juli 2024)",
        ["Model", "RMSE", "MAE", "MASE (lag-1)", "MASE (s=52)", "MAPE"],
        tab15_rows,
        "Hasil pengolahan penulis (tab10_multistep_12w.csv). Nilai terbaik tiap metrik dicetak tebal.",
        widths=[4.6, 2.0, 2.0, 2.1, 2.1, 2.2],
        font_size=8.4,
        left_cols={0},
        bold_rows={0},
    )

    body(
        doc,
        "Evaluasi tambahan skema multi-step 12 minggu dari asal tunggal akhir Validasi (`2024-07-29`, Tabel 15 dan Gambar 8) kian memperjelas "
        "perilaku jangka menengah masing-masing model: **M1: Ridge** rekursif bertahan di peringkat pertama RMSE (`4,6341` µg/m³), tepat di atas "
        "`Naif (konstan)` (`4,6433` µg/m³; MAE `2,7686`) dan `M2: Random Forest` (`4,7064` µg/m³). Sebaliknya, dua model ARIMA/SARIMA "
        "stasioner `d = 0`—yakni `K2: ARIMA(1, 0, 1)` (`RMSE = 6,9517`, `MAPE = 42,95%`) dan `K3: SARIMA(2, 0, 0)(1, 0, 0)[52]` "
        "(`RMSE = 7,4608`, `MAPE = 44,62%`)—perlahan menanjak kembali menuju rata-rata historis pra-uji (`~24,5` µg/m³) pada Gambar 8, "
        "mengakibatkan MASE (> 1,06) lebih buruk daripada pembanding naif konstan.",
    )

    add_figure(
        doc,
        FIG / "fig08_multistep_12w.png",
        "Evaluasi tambahan: peramalan rekursif multi-step 12 minggu dari asal tunggal (2024-07-29)",
        "Hasil pengolahan penulis (fig08_multistep_12w.png).",
        width_cm=10.8,
    )


# =====================================================================
# BAB 5 — PEMBAHASAN
# =====================================================================
def build_bab5(doc: Document) -> None:
    heading(doc, "BAB 5. PEMBAHASAN", 1, center=True)

    heading(doc, "5.1 Trade-off Bias–Variansi dan Keterbatasan Ukuran Sampel (n = 116)", 2)
    body(
        doc,
        "Pertanyaan fundamental mengapa **M1: Ridge Regression** (`alpha = 10,0`) serta pohon dangkal (`max_depth = 3`) mendominasi "
        "pada validasi maupun uji dapat dijelaskan langsung melalui konsep *bias–variansi* pada ukuran sampel terbatas. Dengan panjang seri "
        "total 116 minggu, model ML sesungguhnya hanya berlatih pada 84–95 baris efektif (`MIN_WARMUP = 8`) di fase validasi dan 96–107 "
        "baris di fase uji. Pada ruang sampel seukuran itu, estimator berkapasitas tinggi atau berkedalaman bebas memiliki derajat variansi "
        "yang tinggi terhadap derau mingguan. Penalti L2 yang cukup besar (`alpha = 10,0`) pada Ridge menyusutkan besaran koefisien fitur "
        "sehingga variansi out-of-sample turun drastis tanpa melumpuhkan sinyal utama `lag_1` dan `week_sin`.",
    )
    body(
        doc,
        "Sementara itu, ketersediaan hanya 116 minggu setara dengan **~2,23 siklus tahunan** (hanya 1,77 siklus pada Blok Latih dan 2,0 siklus "
        "pada Pra-uji). Akibatnya, estimasi parameter musiman tahunan pada `K3: SARIMA(2,0,0)(1,0,0)[52]` hanya memiliki replikasi sangat minim "
        "sehingga koefisien `ar.S.L52 = 0,244` gagal mencapai signifikansi statistik (p = 0,1116). Ketidakpastian estimasi musiman panjang "
        "ini menjelaskan mengapa **B2: Naif Musiman (m=52)** mencatat galat tertinggi pada validasi (`7,9469`) maupun uji (`8,5851`) dan "
        "mengapa komponen musiman pada K3 berubah menjadi beban ketika pola Oktober 2024 tidak mengulang lonjakan Oktober 2023.",
    )

    heading(doc, "5.2 Pergeseran Level Blok Uji, Ekstrapolasi Model Pohon, dan Target Level vs Selisih", 2)
    body(
        doc,
        "Temuan empiris paling menonjol dalam eksperimen ini adalah interaksi antara **pergeseran level distribusi (*level shift*)** di "
        "Blok Uji dengan karakteristik **ekstrapolasi** masing-masing keluarga model serta pilihan formulasi target (`level` vs `diff`). "
        "Secara alamiah, Blok Latih (`mean = 24,50` µg/m³) dan Blok Validasi (`mean = 25,49` µg/m³) berada pada rezim konsentrasi sedang–tinggi "
        "yang serupa. Oleh karena itu, penyetelan jujur pada validasi mengunci target **level** bagi kedua model pohon (`M2: Random Forest` dan "
        "`M3: XGBoost`) dengan selisih besar terhadap target selisih (RMSE validasi `5,61` vs `6,81` pada RF; `5,79` vs `6,92` pada XGBoost). "
        "Namun ketika Blok Uji memasuki musim kemarau dengan rata-rata turun ke **`16,88` µg/m³**, dua kelemahan struktural langsung terekspos:",
    )
    bullet(
        doc,
        "**Ketidakmampuan ekstrapolasi model berbasis pohon (`M2` & `M3` bertarget `level`):** Pohon keputusan mempartisi ruang fitur dan "
        "menghasilkan prediksi berupa rata-rata nilai target di dalam daun latih (*leaf average*). Ketika distribusi bergeser turun mendekati "
        "tepi bawah domain latih, model pohon tidak mampu mengekstrapolasi secara mulus ke level baru. Hal ini tampak nyata pada `M3: XGBoost` "
        "yang seluruh prediksinya terkunci di pita `19,38–23,68` µg/m³ (selalu di atas nilai aktual pada 11 dari 12 minggu normal uji, "
        "menyebabkan `MAPE = 36,23%`). Random Forest (`M2`) mengalami bias naik serupa tetapi lebih lunak karena *bagging* pohon dangkal.",
    )
    bullet(
        doc,
        "**Efek mean reversion model klasik stasioner (d = 0):** Model `K2: ARIMA(1, 0, 1)` dan `K3: SARIMA(2, 0, 0)(1, 0, 0)[52]` bersifat "
        "stasioner terhadap konstanta (`intercept > 0`), sehingga secara teoretis prakiraannya tertarik pulang menuju rata-rata historis tak "
        "bersyarat (`~24,5` µg/m³). Efek ini memicu bias ke atas pada 1-langkah (RMSE K2 `5,4384`; K3 `5,9023`) dan memburuk drastis saat "
        "horizon diperpanjang pada skema multi-step 12 minggu (K2 `6,9517`; K3 `7,4608` pada Tabel 15).",
    )
    bullet(
        doc,
        "**Ketangguhan penjangkaran target selisih (diff) pada M1: Ridge:** Dengan meramal Δy(t) dan merekonstruksi ŷ(t) = y(t − 1) + Δŷ(t), "
        "Ridge secara otomatis berjangkar pada posisi rezim terbaru `y(t − 1)` sekaligus memanfaatkan bobot negatif `lag_1` (`−3,634`) untuk "
        "mengoreksi lonjakan ekstrem sesaat. Mekanisme ini memungkinkannya meraih akurasi tertinggi baik pada rolling 1-langkah maupun "
        "multi-step 12 minggu, sembari tetap menjadi pemenang realistis melampaui `Naif (lag-1)` (`−16,8%` RMSE).",
    )

    heading(doc, "5.3 Kualitas Fitur Kalender, Efek Puncak Sekunder, dan Kontras RMSE vs MAE", 2)
    body(
        doc,
        "Analisis kepentingan fitur (Tabel 10) mengungkap peran bermata dua fitur kalender (`week_sin`, `week_cos`): ketika siklus "
        "musiman konsisten antara Latih dan Validasi (April–Juli), `week_sin` menjadi penyumbang terkuat RF (`30,32%`), XGBoost (`41,48%`), "
        "dan Ridge (`21,14%`), namun ketika Oktober 2024 gagal mengulang puncak Oktober 2023, ketergantungan pada posisi kalender atau "
        "lag-52 justru menimbulkan *over-prediction*. Kontras **RMSE** vs **MAE** pada `M2: Random Forest` (`RMSE = 4,9071` #2 vs `MAE = 4,0433` "
        "#5, di bawah `SES = 3,8438` dan `Naif = 3,8105`) mencerminkan bobot kuadratik RMSE terhadap puncak `2024-09-23` (galat RF `+11,42` "
        "lebih kecil daripada SES `+14,77`), sedangkan SES lebih dekat di 11 minggu normal lainnya.",
    )

    heading(doc, "5.4 Refleksi Metodologis: Pelajaran dari Ablasi SARIMA dan Dekomposisi STL", 2)
    body(
        doc,
        "Dua koreksi Tahap 1–2 krusial bagi kesahihan studi: (1) penetapan `enforce_stationarity=True` mengakhiri pembakaran 53–55 amatan "
        "oleh `enforce_stationarity=False` sehingga seluruh `n = 92` terestimasi sah tanpa distorsi AIC, menaikkan kinerja K3 validasi dari "
        "`5,9841` ke `5,4083` µg/m³; serta (2) pergantian dari STL default (`86/92` residual nol artifisial) ke Harmonik Fourier K=2 + Tren Linier "
        "memberi ukuran kekuatan musiman yang jujur (`F_S = 0,474`, bukan `0,936`).",
    )


# =====================================================================
# BAB 6 — KESIMPULAN
# =====================================================================
def build_bab6(doc: Document) -> None:
    heading(doc, "BAB 6. KESIMPULAN DAN SARAN", 1, center=True)

    heading(doc, "6.1 Jawaban Pertanyaan Proyek", 2)
    body(
        doc,
        "Menjawab pertanyaan proyek secara jujur: **secara numerik, model machine learning lebih unggul daripada model klasik pada Blok Uji "
        "PM2,5 mingguan Kota Surakarta (n = 12), namun selisihnya belum terbukti signifikan secara statistik dan sangat bergantung pada formulasi "
        "target serta jenis model.** Temuan kunci dirangkum sebagai berikut:",
    )
    for item in (
        "**Model Terbaik Blok Uji:** **M1: Ridge** (`F3_lengkap`, **target selisih diff**, `alpha = 10,0`) mencatat performa terbaik di seluruh metrik (`RMSE = 4,5149` µg/m³; `MAE = 3,0359`; `MASE lag-1 = 0,4835`; `MAPE = 16,70%`), unggul `16,8%` atas `Naif (lag-1)` dan tetap nomor satu pada multi-step 12 minggu (`RMSE = 4,6341`).",
        "**Peringkat Terkunci Validasi (K* vs M*):** Meskipun **M* = Random Forest** (`RMSE = 4,9071`) mengalahkan **K* = SARIMA(2,0,0)(1,0,0)[52]** (`RMSE = 5,9023`), model pohon bertarget level (`M2` dan `M3: XGBoost` `RMSE = 6,0945`) melemah akibat penurunan level Blok Uji (`16,88` vs `24,50` µg/m³ latih).",
        "**Signifikansi Diebold-Mariano:** Uji dua sisi `K* vs M*` memberi `DM = 1,3536` (`p = 0,2030` kuadratik; `p = 0,3482` absolut) dan `M1 vs K*` memberi `p = 0,1371`; karena kuasa uji rendah pada `n = 12`, hasil tidak signifikan tidak membuktikan kesetaraan model.",
    ):
        bullet(doc, item)

    heading(doc, "6.2 Rekomendasi Konkret bagi Pemangku Kepentingan", 2)
    for rec in (
        "**Peringatan Dini DLH & Dinas Kesehatan Surakarta:** Terapkan **M1: Ridge target selisih (`F3_lengkap`, `alpha = 10,0`)** sebagai prakiraan mingguan jangka pendek utama (`MAE ~3,04` µg/m³) karena cepat beradaptasi saat pergeseran rezim.",
        "**Panduan Pemilihan Klasik vs ML:** Pilih **klasik parsimonious (`SES`/`ARIMA`)** bila sampel sangat pendek (`n < 80`) atau membutuhkan interval prediksi analitis; pilih **Ridge target selisih** untuk deret pendek–menengah (`n ~ 80–150`) yang rentan *level shift*; hindari model pohon bertarget level maupun SARIMA siklus tahunan m=52 saat siklus latih <= 2 tahun.",
    ):
        bullet(doc, rec)

    heading(doc, "6.3 Keterbatasan dan Saran Pengembangan", 2)
    body(
        doc,
        "Keterbatasan utama studi ialah penggunaan data grid CAMS (bukan sensor AQMS darat lokal) tanpa peubah meteorologi eksogen, "
        "panjang seri homogen terbatas 116 minggu (~2,23 siklus tahunan) dengan `n_uji = 12` yang menyebabkan kuasa uji DM rendah, serta "
        "heteroskedastisitas bersyarat pada residual klasik (`ARCH-LM p <= 0,015`). Studi lanjutan disarankan mengkalibrasi data CAMS terhadap "
        "AQMS darat Surakarta, menyertakan kovariat cuaca (hujan, angin, kelembaban, titik panas), serta menguji model varians bersyarat "
        "(ARIMA-GARCH) atau *conformal prediction* untuk interval ketidakpastian yang lebih terkalibrasi.",
    )


# =====================================================================
# DAFTAR PUSTAKA (APA 7 — >= 8 RUJUKAN TERVERIFIKASI)
# =====================================================================
def build_daftar_pustaka(doc: Document) -> None:
    page_break(doc, record_gdocs=True)
    heading(doc, "DAFTAR PUSTAKA", 1, center=True)

    refs = [
        ("Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). ", "Time series analysis: Forecasting and control", " (5th ed.). Wiley."),
        ("Breiman, L. (2001). Random forests. ", "Machine Learning", ", 45(1), 5–32. https://doi.org/10.1023/A:1010933404324"),
        ("Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Dalam ", "Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining", " (hlm. 785–794). ACM. https://doi.org/10.1145/2939672.2939785"),
        ("Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990). STL: A seasonal-trend decomposition procedure based on loess. ", "Journal of Official Statistics", ", 6(1), 3–73."),
        ("Cohen, A. J., Brauer, M., Burnett, R., Anderson, H. R., Frostad, J., Estep, K., Balakrishnan, K., Brunekreef, B., Dandona, L., Dandona, R., Feigin, V., Freedman, G., Hubbell, B., Jobling, A., Kan, H., Knibbs, L., Liu, Y., Martin, R., Morawska, L., ... Forouzanfar, M. H. (2017). Estimates and 25-year trends of the global burden of disease attributable to ambient air pollution: An analysis of data from the Global Burden of Diseases Study 2015. ", "The Lancet", ", 389(10082), 1907–1918. https://doi.org/10.1016/S0140-6736(17)30505-6"),
        ("Copernicus Atmosphere Monitoring Service. (2024). ", "CAMS global reanalysis (EAC4)", ". ECMWF. https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4"),
        ("Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. ", "Journal of Business & Economic Statistics", ", 13(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599"),
        ("Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. ", "Technometrics", ", 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634"),
        ("Hyndman, R. J., & Athanasopoulos, G. (2021). ", "Forecasting: Principles and practice", " (3rd ed.). OTexts. https://otexts.com/fpp3/"),
        ("Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. ", "International Journal of Forecasting", ", 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001"),
        ("Open-Meteo. (2026). ", "Air quality API documentation", ". https://open-meteo.com/en/docs/air-quality-api"),
        ("Shumway, R. H., & Stoffer, D. S. (2017). ", "Time series analysis and its applications: With R examples", " (4th ed.). Springer."),
    ]
    for pre, it, post in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.left_indent = Cm(1.25)
        p.paragraph_format.first_line_indent = Cm(-1.25)
        g_runs = []
        for seg, is_it in ((pre, False), (it, True), (post, False)):
            if seg:
                r = p.add_run(seg)
                r.font.name = TNR
                r.font.size = Pt(12)
                r.italic = is_it
                g_runs.append({
                    "text": seg, "bold": False, "italic": is_it,
                    "font_family": TNR, "font_size": 12.0, "text_color": "#000000",
                })
        if GDOCS_OPS is not None:
            GDOCS_OPS.append({
                "op": "rich-text",
                "alignment": "START",
                "line_spacing": 150,
                "space_below": 5,
                "indent_start": 35.43,
                "indent_first_line": 0,
                "runs": g_runs,
            })


# =====================================================================
# LAMPIRAN A–D
# =====================================================================
def build_lampiran(doc: Document, res: dict) -> None:
    # LAMPIRAN A
    page_break(doc, record_gdocs=True)
    heading(doc, "LAMPIRAN A. PEMBAGIAN PERAN ANGGOTA", 1, center=True)
    body(
        doc,
        "Proyek akhir dikerjakan oleh lima anggota kelompok Program Studi Sains Data UNS dengan daftar identitas final pada Tabel 16. "
        "Nomor kelompok dan pembagian peran final belum ditetapkan secara resmi dan saat ini masih berstatus `[TBD]`; kolom lingkup "
        "tugas pada tabel menyajikan draf rekomendasi berdasarkan kontribusi komponen kerja untuk dimintakan konfirmasi anggota.",
        first_line=False,
    )
    add_table(
        doc,
        "Identitas resmi anggota kelompok dan draf rekomendasi pembagian peran [TBD]",
        ["No.", "Nama Lengkap", "NIM", "Status Nomor Kelompok & Rekomendasi Peran"],
        [[str(i + 1), nm, nim, role] for i, (nm, nim, role) in enumerate(DRAFT_ROLES)],
        "Dokumentasi tim kelompok [Nomor Kelompok & Pembagian Peran: TBD menunggu konfirmasi final].",
        widths=[1.0, 4.3, 2.2, 7.5],
        font_size=8.8,
        left_cols={1, 3},
    )

    # LAMPIRAN B
    page_break(doc, record_gdocs=True)
    heading(doc, "LAMPIRAN B. KODE INTI PIPELINE ANALISIS", 1, center=True)
    body(
        doc,
        "Kode lengkap dan reproduksibel proyek akhir tersimpan pada notebook `notebooks/03_proyek_akhir_klasik_vs_ml.ipynb` "
        "(38 cell total, 25 code cell berurutan) di repositori `github.com/trishagarniss/adt-project` (cabang `hokya`), disertai "
        "skrip akuisisi & homogenitas pada `src/` dan generator laporan `src/build_final_report.py`. Di bawah ini disajikan "
        "kutipan langsung sel inti dari notebook terverifikasi Fase 5 (setup seed, validasi/dekomposisi, protokol rolling/DM, "
        "klasik & ablasi, fitur kausal + uji anti-kebocoran, grid ML faktorial, serta evaluasi blok uji).",
        first_line=False,
    )
    nb = nbformat.read(NB_PATH, as_version=4)
    code_sections = [
        ("B.1 Setup Reproduksibilitas & Validasi Data (Cell 1 & Cell 3)", [1, 3]),
        ("B.2 Audit Dekomposisi Harmonik vs STL & Uji Stasioneritas (Cell 5 & Cell 7)", [5, 7]),
        ("B.3 Protokol Rolling-Origin, Metrik, & Uji Diebold-Mariano (Cell 10)", [10]),
        ("B.4 Model Klasik, Ablasi Stationarity, & Diagnostik (Cell 14 & Cell 15)", [14, 15]),
        ("B.5 Rekayasa Fitur Kausal, Causal Slicing, & Automated Leakage Check (Cell 18 & Cell 19)", [18, 19]),
        ("B.6 Penyetelan Grid ML Faktorial & Evaluasi Blok Uji Terkunci (Cell 21, 23 & Cell 30)", [21, 23, 30]),
    ]
    for sec_title, cell_ids in code_sections:
        heading(doc, sec_title, 2)
        for cid in cell_ids:
            src_code = nb.cells[cid]["source"].strip()
            p_hdr = doc.add_paragraph(style="KodeLaporan")
            hdr_line = f"# --- Cell {cid} (03_proyek_akhir_klasik_vs_ml.ipynb) ---"
            rh = p_hdr.add_run(hdr_line)
            rh.bold = True
            for ln in src_code.splitlines():
                pc = doc.add_paragraph(style="KodeLaporan")
                pc.add_run(ln if ln else " ")
            if GDOCS_OPS is not None:
                GDOCS_OPS.append({
                    "op": "append",
                    "text": hdr_line + "\n" + src_code,
                    "font_family": "Consolas",
                    "font_size": 7.5,
                    "bold": False,
                    "italic": False,
                    "text_color": "#111827",
                    "paragraph_bg_color": "#F5F5F5",
                    "alignment": "START",
                    "line_spacing": 100,
                    "space_above": 2,
                    "space_below": 4,
                })

    # LAMPIRAN C
    page_break(doc, record_gdocs=True)
    heading(doc, "LAMPIRAN C. KELUARAN TAMBAHAN, HOMOGENITAS, DAN REPRODUKSIBILITAS", 1, center=True)
    body(
        doc,
        "Bagian ini memuat tabel rincian penuh seluruh 24 kandidat model klasik & pembanding pada validasi (Tabel 17), estimasi "
        "lengkap koefisien/SE/z/CI 95% model klasik terpilih pada pra-uji (Tabel 18), seluruh 29 skor kepentingan fitur model ML "
        "(Tabel 19), serta bukti visual pemeriksaan homogenitas rasio PM10/PM2,5 November 2024 (Gambar 9).",
        first_line=False,
    )

    tab2_full = read_tab("tab02_classical_validation.csv")
    t17_rows = []
    for _, r in tab2_full.iterrows():
        t17_rows.append([
            r["Kelompok"],
            r["Model"],
            "—" if pd.isna(r["d_latih"]) else str(int(r["d_latih"])),
            str(int(r["n_eff_latih"])),
            num2(r["AICc_latih"]),
            num(r["LB20_p_latih"], 3),
            num4(r["RMSE"]),
            num4(r["MAE"]),
            num2(r["MAPE"]) + "%",
        ])
    add_table(
        doc,
        "Rekap lengkap seluruh 24 kandidat klasik (enforce=True) dan pembanding pada Blok Validasi",
        ["Kelompok", "Model", "d", "n_eff", "AICc", "LB20 p", "RMSE Val", "MAE Val", "MAPE"],
        t17_rows,
        "Hasil pengolahan penulis (tab02_classical_validation.csv).",
        widths=[1.7, 3.6, 0.7, 1.0, 1.4, 1.3, 1.8, 1.8, 1.7],
        font_size=7.6,
        left_cols={0, 1},
        bold_rows={0},
    )

    coef_df = read_tab("tab03b_classical_coefficients.csv")
    t18_rows = []
    for _, r in coef_df.iterrows():
        t18_rows.append([
            r["Model"],
            r["Parameter"],
            num4(r["Koefisien"]),
            num4(r["Std_Error"]),
            num(r["z_stat"], 3),
            pval(r["p_value"]),
            f"[{num(r['CI_95_Bawah'], 3)}; {num(r['CI_95_Atas'], 3)}]" if not pd.isna(r["CI_95_Bawah"]) else "—",
        ])
    add_table(
        doc,
        "Estimasi lengkap koefisien, standard error, z-statistik, p-value, dan CI 95% model klasik (Pra-uji n = 104)",
        ["Model", "Parameter", "Koefisien", "Std. Error", "z-stat", "p-value", "Interval Kepercayaan 95%"],
        t18_rows,
        "Hasil pengolahan penulis (tab03b_classical_coefficients.csv).",
        widths=[3.2, 2.0, 1.7, 1.7, 1.5, 1.6, 3.3],
        font_size=7.8,
        left_cols={0, 1},
    )

    imp_full = read_tab("tab06b_ml_feature_importance.csv")
    t19_rows = []
    for _, r in imp_full.iterrows():
        t19_rows.append([
            r["Model"],
            r["FeatureSet"],
            r["Target"],
            r["Fitur"],
            num4(r["Nilai_Mentah"]),
            num4(r["Kepentingan_Relatif"]),
            r["Metrik_Penting"],
        ])
    add_table(
        doc,
        "Rekap lengkap 29 skor kepentingan fitur pra-uji (0:104) model Machine Learning",
        ["Model", "Set Fitur", "Target", "Fitur", "Nilai Mentah", "Relatif", "Metode Pengukuran"],
        t19_rows,
        "Hasil pengolahan penulis (tab06b_ml_feature_importance.csv).",
        widths=[2.2, 1.8, 1.35, 1.9, 1.8, 1.7, 4.25],
        font_size=7.6,
        left_cols={0, 1, 3, 6},
    )

    env = res["env"]
    body(
        doc,
        "**Verifikasi Lingkungan dan Reproduksibilitas (Fase 5):** Seluruh eksperimen dijalankan pada lingkungan `.venv` "
        f"(`Python {env['python']}`, `{env['os']}`) dengan `RANDOM_SEED = {env['random_seed']}` serta `n_jobs = 1` pada "
        f"Random Forest dan XGBoost; versi pustaka terpin pada `requirements.txt` (`numpy {env['numpy']}`, `pandas {env['pandas']}`, "
        f"`scipy {env['scipy']}`, `statsmodels {env['statsmodels']}`, `scikit-learn {env['scikit_learn']}`, `xgboost {env['xgboost']}`, "
        f"`matplotlib {env['matplotlib']}`, `pip check` bersih). Dua eksekusi ulang bersih berturut-turut melalui "
        "`jupyter nbconvert --execute` menghasilkan `execution_count` berurutan `1..25` tanpa error maupun peringatan, serta "
        "**selisih numerik maksimum `0,000e+00`** pada seluruh 758 entri numerik JSON dan 17 tabel CSV (`tab00`–`tab10`).",
        first_line=False,
    )

    if FIG_BREAK.exists():
        add_figure(
            doc,
            FIG_BREAK,
            "Pemeriksaan homogenitas rasio bulanan PM10/PM2,5 Surakarta dan patahan struktural model CAMS November 2024",
            "Open-Meteo / CAMS EAC4 (diakses 29 Oktober 2026), outputs/figures/fig01_data_break.png.",
            width_cm=11.8,
        )

    # LAMPIRAN D
    page_break(doc, record_gdocs=True)
    heading(doc, "LAMPIRAN D. PERNYATAAN PENGGUNAAN ALAT BANTU AI", 1, center=True)
    body(
        doc,
        "Alat bantu kecerdasan buatan (AI) dimanfaatkan secara terbatas dan bertanggung jawab sebagai asisten pemrograman "
        "dan penyuntingan untuk membantu audit anti-kebocoran kode notebook, pembuatan struktur tabel/grafik reproduksibel, "
        "verifikasi konsistensi keluaran antar-artefak, serta penyelarasan tata bahasa baku laporan. Seluruh perumusan "
        "masalah penelitian, keputusan metodologis, penguncian model sebelum blok uji dibuka, verifikasi eksekusi penuh "
        "pada lingkungan lokal, serta interpretasi hasil ilmiah dilakukan, diperiksa, dan dipertanggungjawabkan sepenuhnya "
        "oleh kelima anggota tim penyusun tanpa ada angka atau hasil eksperimen fiktif.",
        first_line=False,
    )


def main() -> None:
    global TABLES, FIGURES, GDOCS_OPS, GDOCS_IMGS
    parser = argparse.ArgumentParser()
    parser.add_argument("--gdocs-dir", type=Path, default=None, help="Ekspor operasi batch JSON untuk Google Docs.")
    args, _ = parser.parse_known_args()

    TABLES = 0
    FIGURES = 0
    if args.gdocs_dir is not None:
        GDOCS_OPS = [{"op": "set-default-style", "font_family": TNR, "font_size": 12, "text_color": "#000000", "line_spacing": 150}]
        GDOCS_IMGS = []
    else:
        GDOCS_OPS = None
        GDOCS_IMGS = None

    res = load_json()
    raw = pd.read_csv(ROOT / "data" / "raw" / "openmeteo_pm25_surakarta_hourly.csv")
    raw["pm2_5"] = pd.to_numeric(raw["pm2_5"], errors="coerce")
    ratios = pd.read_csv(ROOT / "data" / "processed" / "pm25_pm10_monthly.csv")
    monthly = pd.read_csv(ROOT / "data" / "processed" / "pm25_surakarta_monthly_model.csv")
    pre = ratios.loc[ratios["homogeneous"], "ratio"]
    post = ratios.loc[~ratios["homogeneous"], "ratio"]
    raw_info = {
        "n_raw": int(len(raw)),
        "n_valid": int(raw["pm2_5"].notna().sum()),
        "n_miss": int(raw["pm2_5"].isna().sum()),
        "n_pre": int(len(pre)),
        "mean_pre": float(pre.mean()),
        "sd_pre": float(pre.std()),
        "n_post": int(len(post)),
        "mean_post": float(post.mean()),
        "sd_post": float(post.std()),
        "n_monthly": int(len(monthly)),
    }

    doc = setup_document()
    build_cover(doc)
    if GDOCS_OPS is not None:
        GDOCS_OPS.append({"op": "page-break"})
    build_ringkasan(doc)
    build_bab1(doc, res)
    build_bab2(doc, res, raw_info, ratios)
    build_bab3(doc, res)
    build_bab4(doc, res)
    build_bab5(doc)
    build_bab6(doc)
    build_daftar_pustaka(doc)
    build_lampiran(doc, res)

    OUT.mkdir(parents=True, exist_ok=True)
    doc.save(DOCX_PATH)
    print(f"DOCX tersimpan: {DOCX_PATH} ({DOCX_PATH.stat().st_size} bytes)")
    print(f"Total Tabel bernomor: {TABLES} | Total Gambar bernomor: {FIGURES}")

    if args.gdocs_dir is not None and GDOCS_OPS is not None:
        args.gdocs_dir.mkdir(parents=True, exist_ok=True)
        (args.gdocs_dir / "all_ops.json").write_text(json.dumps(GDOCS_OPS, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.gdocs_dir / "img_manifest.json").write_text(json.dumps(GDOCS_IMGS, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Google Docs ops tersimpan: {len(GDOCS_OPS)} ops, {len(GDOCS_IMGS)} image placeholders -> {args.gdocs_dir}")


if __name__ == "__main__":
    main()
