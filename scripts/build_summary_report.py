# -*- coding: utf-8 -*-
"""
课程设计总结报告 —— .docx 渲染器（阶段七 C）

读取 `scripts/_report_content.py` 的 COVER 与 CONTENT，渲染为符合教师模板
`03《机器学习期末答辩》总结报告-模板.doc` 结构的 Word 文档。

用法：
    python scripts/build_summary_report.py
    python scripts/build_summary_report.py --out artifacts/course_design/xxx.docx

排版约定（尽量贴近教师模板）：
  - 纸张 A4，页边距上下 2.54cm、左右 3.17cm
  - 正文宋体小四（12pt），1.38 倍行距，首行缩进 2 字符
  - 一级标题黑体三号加粗居中；二级标题黑体四号；三级标题黑体小四
  - 图题、表题宋体五号加粗居中
  - 表格采用「三线表」风格：仅上框线、表头下框线、下框线
  - 页眉：河南农业大学软件学院   《机器学习期末答辩》总结报告（页脚为空）
"""

import argparse
import logging
import math
import os
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._report_content import CONTENT, COVER  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FONT_SONG = "宋体"
FONT_HEI = "黑体"
FONT_TNR = "Times New Roman"
FONT_MONO = "Consolas"
# 代码块里的中文不能跟着 Consolas：Consolas 无中文字形，LibreOffice 会回退到
# 日文字体 YuGothicUI，而该字体缺简体字（如“动”“载”“码”“环”），会**静默丢字**，
# 导致 “自动下载” 被渲染成 “自下”。因此 eastAsia 单独指定宋体。
FONT_CODE_CJK = "宋体"

# 页面与边距（A4，上下 2.54cm，左右 3.17cm）
PAGE_W_CM = 21.0
PAGE_H_CM = 29.7
MARGIN_LEFT_CM = 3.17
MARGIN_RIGHT_CM = 3.17
TEXT_WIDTH_CM = PAGE_W_CM - MARGIN_LEFT_CM - MARGIN_RIGHT_CM  # 14.66 cm
# 实测：LibreOffice 排版 inline 图片时，宽度 >14.0 cm 会整体右移约 9 pt
# （≈0.32 cm）且不再按页面居中，右缘压进页边距。因此插图宽上限取 14.0 cm，
# 而不是理论可用宽 14.66 cm。详见 scripts/_sweep_figure_width.py。
FIG_SAFE_WIDTH_CM = 14.0

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def set_run_font(run, cn_font, size_pt, bold=False, latin_font=None,
                 color=None):
    """同时设置中英文字体（python-docx 需要显式写 eastAsia）。"""
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.name = latin_font or cn_font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), latin_font or cn_font)
    rfonts.set(qn("w:hAnsi"), latin_font or cn_font)
    rfonts.set(qn("w:eastAsia"), cn_font)
    if color is not None:
        run.font.color.rgb = color


def set_para_format(para, first_line_indent_chars=0.0, space_before=0,
                    space_after=0, line_spacing=1.5,
                    align=WD_ALIGN_PARAGRAPH.JUSTIFY, left_indent_cm=0.0):
    """设置段落格式。首行缩进以字符为单位（通过 w:firstLineChars 实现）。"""
    pf = para.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    pf.alignment = align
    if left_indent_cm:
        pf.left_indent = Cm(left_indent_cm)
    if first_line_indent_chars:
        ppr = para._p.get_or_add_pPr()
        ind = ppr.find(qn("w:ind"))
        if ind is None:
            ind = OxmlElement("w:ind")
            ppr.append(ind)
        ind.set(qn("w:firstLineChars"), str(int(first_line_indent_chars * 100)))


def add_page_break(doc):
    para = doc.add_paragraph()
    set_para_format(para, align=WD_ALIGN_PARAGRAPH.LEFT)
    para.add_run().add_break(WD_BREAK.PAGE)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    """设置单元格边框。参数为边框宽度（单位 1/8 pt），None 表示无边框。"""
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge, width in (("top", top), ("bottom", bottom),
                        ("left", left), ("right", right)):
        tag = f"w:{edge}"
        el = borders.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            borders.append(el)
        if width is None:
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(width))
            el.set(qn("w:color"), "000000")


def set_table_three_line(table, header_rows=1):
    """三线表：表格上框、表头下框、表格下框为实线，其余无线。"""
    tbl_pr = table._tbl.tblPr

    borders = tblpr_child(tbl_pr, "tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "nil")

    n_rows = len(table.rows)
    for r_i, row in enumerate(table.rows):
        for cell in row.cells:
            top = 12 if r_i == 0 else None
            bottom = None
            if r_i == header_rows - 1:
                bottom = 8          # 表头下框线
            if r_i == n_rows - 1:
                bottom = 12         # 表格下框线
            set_cell_borders(cell, top=top, bottom=bottom)


def set_repeat_header(row):
    """表头跨页重复。"""
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def set_row_cant_split(row):
    """禁止单元格内容跨页断开。

    默认情况下 Word / LibreOffice 允许一行表格被分页切断，实测表 2-1 的
    「内存」行说明文字就被切成「训练时数据加载与图像解码的主要」+ 下一页的
    「开销来源」，读起来像被裁掉。加上 w:cantSplit 后整行会整体移到下一页。
    """
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        el = OxmlElement("w:cantSplit")
        el.set(qn("w:val"), "true")
        tr_pr.append(el)


def keep_table_together(table):
    """尽量让整张表排在同一页。

    OOXML 没有「表格不跨页」属性，通行做法是给除最后一行外的所有行内段落
    设 keep_with_next，排版引擎据此把表格当作不可分割的整体。表格本身若超过
    一页高度则此约束会被忽略（本项目所有表均不超过 18 行，不会触发）。
    """
    rows = table.rows
    for row in rows[:-1]:
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.keep_with_next = True


def add_footer_text(section, text):
    """页脚居中写入一行文字。"""
    footer = section.footer
    para = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.text = ""
    run = para.add_run(text)
    set_run_font(run, FONT_SONG, 9, bold=False, latin_font=FONT_TNR)


def add_page_number_footer(section, left_text):
    """页脚：左侧文字 + 右侧页码。"""
    footer = section.footer
    para = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    para.text = ""
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 制表位以正文左边界为原点，右对齐位不能超过正文可用宽度，
    # 否则页码会被推到右边距之外（实测 9000 twips 时越界约 1.2 cm）。
    avail_twips = int(section.page_width.twips
                      - section.left_margin.twips
                      - section.right_margin.twips)

    # 用制表位实现左右分栏
    ppr = para._p.get_or_add_pPr()
    tabs = OxmlElement("w:tabs")
    for pos, val in ((0, "left"), (avail_twips, "right")):
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), val)
        tab.set(qn("w:pos"), str(pos))
        tabs.append(tab)
    ppr.append(tabs)

    run = para.add_run(left_text)
    set_run_font(run, FONT_SONG, 9, latin_font=FONT_TNR)
    run = para.add_run("\t")
    set_run_font(run, FONT_SONG, 9, latin_font=FONT_TNR)
    run = para.add_run("— ")
    set_run_font(run, FONT_SONG, 9, latin_font=FONT_TNR)

    # PAGE 域
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")

    run = para.add_run()
    set_run_font(run, FONT_SONG, 9, latin_font=FONT_TNR)
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)

    run = para.add_run(" —")
    set_run_font(run, FONT_SONG, 9, latin_font=FONT_TNR)


def add_header(section, left_text, right_text):
    """页眉：左侧校名 + 右侧报告名（制表位两端对齐），下方细横线。

    对齐 03 模板：页眉文字两端对齐、下方一条横线；页脚保持为空。
    """
    header = section.header
    para = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
    para.text = ""

    avail_twips = int(section.page_width.twips
                      - section.left_margin.twips
                      - section.right_margin.twips)

    ppr = para._p.get_or_add_pPr()
    tabs = OxmlElement("w:tabs")
    for pos, val in ((0, "left"), (avail_twips, "right")):
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), val)
        tab.set(qn("w:pos"), str(pos))
        tabs.append(tab)
    ppr.append(tabs)

    # 段落底边框：细横线
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "000000")
    p_bdr.append(bottom)
    ppr.append(p_bdr)

    run = para.add_run(left_text)
    set_run_font(run, FONT_SONG, 9, latin_font=FONT_TNR)
    run = para.add_run("\t")
    set_run_font(run, FONT_SONG, 9, latin_font=FONT_TNR)
    run = para.add_run(right_text)
    set_run_font(run, FONT_SONG, 9, latin_font=FONT_TNR)


# ---------------------------------------------------------------------------
# 封面
# ---------------------------------------------------------------------------
TBLPR_ORDER = [
    "tblStyle", "tblpPr", "tblOverlap", "bidiVisual",
    "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc",
    "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout",
    "tblCellMar", "tblLook", "tblCaption", "tblDescription",
]


def tblpr_child(tbl_pr, tag):
    """取得 tblPr 下指定子元素；不存在则按 schema 顺序插入。

    OOXML 对 CT_TblPr 的子元素顺序有严格要求，乱序或重复会让
    Word / LibreOffice 忽略后写入的值（表现就是表格不居中）。
    """
    el = tbl_pr.find(qn(f"w:{tag}"))
    if el is not None:
        return el

    el = OxmlElement(f"w:{tag}")
    idx = TBLPR_ORDER.index(tag)
    predecessors = {qn(f"w:{t}") for t in TBLPR_ORDER[:idx]}
    anchor = None
    for child in tbl_pr:
        if child.tag in predecessors:
            anchor = child
    if anchor is None:
        tbl_pr.insert(0, el)
    else:
        anchor.addnext(el)
    return el


def set_table_width_cm(table, total_cm):
    """设置表格总宽、居中、固定布局、零缩进、无边框。"""
    tbl_pr = table._tbl.tblPr

    tbl_w = tblpr_child(tbl_pr, "tblW")
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(int(total_cm * 567)))       # 1cm ≈ 567 dxa

    jc = tblpr_child(tbl_pr, "jc")
    jc.set(qn("w:val"), "center")

    ind = tblpr_child(tbl_pr, "tblInd")
    ind.set(qn("w:type"), "dxa")
    ind.set(qn("w:w"), "0")

    layout = tblpr_child(tbl_pr, "tblLayout")
    layout.set(qn("w:type"), "fixed")

    # 单元格内边距：Word 默认左右各 0.19cm，在 8 列的窄表里会把可用
    # 文字宽度吃掉近 1/3，导致「副组长」被拆成「副组/长」。收窄到 0.08cm。
    cell_mar = tblpr_child(tbl_pr, "tblCellMar")
    for edge, twips in (("top", 0), ("left", 45), ("bottom", 0),
                        ("right", 45)):
        el = cell_mar.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            cell_mar.append(el)
        el.set(qn("w:w"), str(twips))
        el.set(qn("w:type"), "dxa")

    borders = tblpr_child(tbl_pr, "tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "nil")


def build_cover(doc):
    # ---- 顶部：校徽 + 书法校名（两列无框表，居中） ----
    logo_w, name_w = 3.2, 10.0
    table = doc.add_table(rows=1, cols=2)
    table.autofit = False
    set_table_width_cm(table, logo_w + name_w)
    table.columns[0].width = Cm(logo_w)
    table.columns[1].width = Cm(name_w)

    cell = table.rows[0].cells[0]
    cell.width = Cm(logo_w)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    cell.text = ""
    para = cell.paragraphs[0]
    set_para_format(para, align=WD_ALIGN_PARAGRAPH.CENTER,
                    space_after=0, line_spacing=1.0)
    run = para.add_run()
    run.add_picture(COVER["logo"], width=Cm(logo_w))

    cell = table.rows[0].cells[1]
    cell.width = Cm(name_w)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    cell.text = ""
    para = cell.paragraphs[0]
    set_para_format(para, align=WD_ALIGN_PARAGRAPH.CENTER,
                    space_after=0, line_spacing=1.0)
    run = para.add_run()
    run.add_picture(COVER["school_name_img"], width=Cm(name_w))

    p = doc.add_paragraph()
    set_para_format(p, space_before=18, space_after=26,
                    align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.5)
    set_run_font(p.add_run(COVER["school"]), FONT_SONG, 22, bold=True)

    p = doc.add_paragraph()
    set_para_format(p, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER,
                    line_spacing=1.5)
    set_run_font(p.add_run(COVER["course"]), FONT_HEI, 28, bold=True)

    p = doc.add_paragraph()
    set_para_format(p, space_after=48, align=WD_ALIGN_PARAGRAPH.CENTER,
                    line_spacing=1.5)
    set_run_font(p.add_run(COVER["doc_type"]), FONT_HEI, 28, bold=True)

    # ---- 字段区：用无框表格保证标签列对齐，取值带下划线 ----
    # 宽度取值使「标签左缘—最长取值右缘」的墨迹居中于页面中线
    LABEL_W, VALUE_W = 2.9, 9.4
    fields = COVER["fields"]

    table = doc.add_table(rows=len(fields), cols=2)
    table.autofit = False
    set_table_width_cm(table, LABEL_W + VALUE_W)

    # 声明列宽（tblGrid），固定布局下必须与单元格宽度一致
    table.columns[0].width = Cm(LABEL_W)
    table.columns[1].width = Cm(VALUE_W)

    for r_i, (label, value) in enumerate(fields):
        row = table.rows[r_i]

        # 标签列：右对齐，使冒号排成一列
        cell = row.cells[0]
        cell.width = Cm(LABEL_W)
        cell.text = ""
        para = cell.paragraphs[0]
        set_para_format(para, space_before=0, space_after=12,
                        align=WD_ALIGN_PARAGRAPH.RIGHT, line_spacing=1.5)
        set_run_font(para.add_run(f"{label}："), FONT_HEI, 13)

        # 取值列：左对齐，值全部带下划线（对齐模板）
        cell = row.cells[1]
        cell.width = Cm(VALUE_W)
        cell.text = ""
        para = cell.paragraphs[0]
        set_para_format(para, space_before=0, space_after=12,
                        align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.5)
        text = value if value else "　" * 7
        run = para.add_run(text)
        set_run_font(run, FONT_SONG, 11)
        run.font.underline = True

    # 底部日期
    for _ in range(2):
        p = doc.add_paragraph()
        set_para_format(p, align=WD_ALIGN_PARAGRAPH.CENTER)

    p = doc.add_paragraph()
    set_para_format(p, space_before=36, align=WD_ALIGN_PARAGRAPH.CENTER,
                    line_spacing=1.5)
    set_run_font(p.add_run(COVER["date_line"]), FONT_SONG, 14, bold=True)


# ---------------------------------------------------------------------------
# 正文元素
# ---------------------------------------------------------------------------
def render_heading(doc, text, level):
    if level == 1:
        p = doc.add_paragraph()
        set_para_format(p, space_before=12, space_after=8,
                        align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.5)
        set_run_font(p.add_run(text), FONT_HEI, 16, bold=True)
    elif level == 2:
        p = doc.add_paragraph()
        set_para_format(p, space_before=8, space_after=6,
                        align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.5)
        set_run_font(p.add_run(text), FONT_HEI, 14, bold=True)
    else:
        p = doc.add_paragraph()
        set_para_format(p, space_before=6, space_after=4,
                        align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.5)
        set_run_font(p.add_run(text), FONT_HEI, 12, bold=True)


def render_paragraph(doc, text, indent=True):
    p = doc.add_paragraph()
    set_para_format(p, first_line_indent_chars=2.0 if indent else 0.0,
                    space_after=0, line_spacing=1.30)
    add_rich_text(p, text, FONT_SONG, 12)


def add_rich_text(para, text, cn_font, size_pt):
    """支持 **加粗** 与 `代码` 两种行内标记。"""
    i = 0
    n = len(text)
    buf = []
    while i < n:
        if text.startswith("**", i):
            j = text.find("**", i + 2)
            if j == -1:
                buf.append(text[i:])
                break
            if buf:
                run = para.add_run("".join(buf))
                set_run_font(run, cn_font, size_pt, latin_font=FONT_TNR)
                buf = []
            run = para.add_run(text[i + 2:j])
            set_run_font(run, cn_font, size_pt, bold=True,
                         latin_font=FONT_TNR)
            i = j + 2
        elif text[i] == "`":
            j = text.find("`", i + 1)
            if j == -1:
                buf.append(text[i:])
                break
            if buf:
                run = para.add_run("".join(buf))
                set_run_font(run, cn_font, size_pt, latin_font=FONT_TNR)
                buf = []
            run = para.add_run(text[i + 1:j])
            set_run_font(run, cn_font, size_pt - 1, latin_font=FONT_MONO)
            i = j + 1
        else:
            buf.append(text[i])
            i += 1
    if buf:
        run = para.add_run("".join(buf))
        set_run_font(run, cn_font, size_pt, latin_font=FONT_TNR)


def render_bullet(doc, text):
    p = doc.add_paragraph()
    set_para_format(p, space_after=0, line_spacing=1.30,
                    left_indent_cm=0.74)
    run = p.add_run("· ")
    set_run_font(run, FONT_SONG, 12, bold=True)
    add_rich_text(p, text, FONT_SONG, 12)


def code_display_cols(line):
    """按显示宽度计算一行代码的列数：CJK 字符占 2 列，ASCII 占 1 列。

    代码块里中英文混排，若只按 len() 估算，含中文的行会被低估一半宽度，
    排版引擎随后在字符中间硬折，折出来的续行顶到最左边。
    """
    cols = 0
    for ch in line:
        cols += 2 if ord(ch) > 0x2E80 else 1
    return cols


def fit_code_font_size(lines, avail_cm, base_pt=8.5, min_pt=6.5):
    """按最宽的一行反算字号，保证整段代码不折行（不低于 min_pt）。

    Consolas 的字符步进约 0.55 em，中文按 1 em 计，故一行的物理宽度为
    (0.55 * ascii列 + 1.0 * cjk列) * 字号。反解字号即可让最宽行刚好放下。
    结果向下取整到 0.1 pt，宁可少一点点，也不要刚好压在边界上折行。
    """
    worst = 0.0
    for line in lines:
        cjk = sum(1 for ch in line if ord(ch) > 0x2E80)
        ascii_cols = len(line) - cjk
        worst = max(worst, 0.55 * ascii_cols + 1.0 * cjk)
    if worst <= 0:
        return base_pt
    pt_per_cm = 72 / 2.54
    need = avail_cm * pt_per_cm / worst
    return max(min_pt, min(base_pt, math.floor(need * 10) / 10))


def render_code(doc, text):
    """代码块：等宽字体、浅灰底、单倍行距，字号按最宽行自适应。

    代码片段要求与源文件逐字一致，因此不在此处改写换行；改用「按最宽行
    收字号」来保证不折行，避免排版引擎在字符中间硬折。
    """
    lines = text.split("\n")
    indent_cm = 0.4
    avail_cm = TEXT_WIDTH_CM - indent_cm * 2
    size_pt = round(fit_code_font_size(lines, avail_cm), 1)
    if size_pt < 8.5:
        logger.info("代码块最宽行 %d 列，字号由 8.5 pt 收到 %.1f pt 以保持不折行",
                    max(code_display_cols(l) for l in lines), size_pt)
    for idx, line in enumerate(lines):
        p = doc.add_paragraph()
        set_para_format(p, space_after=0, line_spacing=1.0,
                        align=WD_ALIGN_PARAGRAPH.LEFT,
                        left_indent_cm=indent_cm)
        pf = p.paragraph_format
        pf.right_indent = Cm(indent_cm)
        if idx < len(lines) - 1:
            pf.space_after = Pt(0)

        # 段落底纹
        ppr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "F5F5F5")
        ppr.append(shd)

        run = p.add_run(line if line else " ")
        # 拉丁字符用 Consolas，中文用宋体：两者分开指定，避免中文回退到
        # 不含简体字形的日文字体后被静默丢字。
        set_run_font(run, FONT_CODE_CJK, size_pt, latin_font=FONT_MONO)

    # 代码块后留一点空隙
    p = doc.add_paragraph()
    set_para_format(p, space_after=0, line_spacing=1.0)


def render_figure(doc, path, caption, width_cm):
    full = path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)
    if not os.path.exists(full):
        raise FileNotFoundError(f"插图不存在: {full}")

    # 图宽同样不能越出正文区，否则会压到右侧页边距
    if width_cm > TEXT_WIDTH_CM:
        logger.info("插图「%s」宽 %.2f cm 超出正文 %.2f cm，已收窄",
                    os.path.basename(path), width_cm, TEXT_WIDTH_CM)
        width_cm = TEXT_WIDTH_CM
    # 实测：图片宽度超过 14.0 cm 后，LibreOffice 会把整个 inline 图形右移约
    # 9 pt（≈0.32 cm）且不再按页面居中，导致右缘压进页边距。图宽不是越大越
    # 好，收到安全上限内可保证左右对称。
    if width_cm > FIG_SAFE_WIDTH_CM:
        logger.info("插图「%s」宽 %.2f cm 超过安全上限 %.2f cm，已收窄",
                    os.path.basename(path), width_cm, FIG_SAFE_WIDTH_CM)
        width_cm = FIG_SAFE_WIDTH_CM

    p = doc.add_paragraph()
    set_para_format(p, space_before=6, space_after=2,
                    align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0)
    # 图片与图题必须同页：否则图沉到页底、图题被挤到下一页，留下半空页
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(full, width=Cm(width_cm))

    cap = doc.add_paragraph()
    set_para_format(cap, space_before=0, space_after=10,
                    align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0)
    set_run_font(cap.add_run(caption), FONT_SONG, 10.5, bold=True,
                 latin_font=FONT_TNR)


def render_table(doc, spec):
    caption = spec["caption"]
    header = spec["header"]
    widths = spec["widths"]
    rows = spec["rows"]

    # 列宽归一：内容声明的列宽是排版意图，若总和超出正文可用宽度
    # 就按比例压缩，否则表格会溢出到右侧页边距。
    total_cm = sum(widths)
    avail_cm = TEXT_WIDTH_CM
    if total_cm > avail_cm:
        scale = avail_cm / total_cm
        widths = [round(w * scale, 3) for w in widths]
        logger.info("表「%s」列宽 %.2f cm 超出正文 %.2f cm，已按 %.4f 归一",
                    caption, total_cm, avail_cm, scale)

    # 表题（表上方）
    cap = doc.add_paragraph()
    set_para_format(cap, space_before=8, space_after=4,
                    align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0)
    set_run_font(cap.add_run(caption), FONT_SONG, 10.5, bold=True,
                 latin_font=FONT_TNR)
    # 表题不能与表格本身被分页拆开
    cap.paragraph_format.keep_with_next = True

    n_cols = len(header)
    table = doc.add_table(rows=1, cols=n_cols)
    table.autofit = False
    set_table_width_cm(table, sum(widths))

    # 声明列宽（tblGrid），固定布局下必须与单元格宽度一致
    for c_i, w in enumerate(widths):
        table.columns[c_i].width = Cm(w)

    # 表头
    hdr_cells = table.rows[0].cells
    for c_i, text in enumerate(header):
        cell = hdr_cells[c_i]
        cell.text = ""
        para = cell.paragraphs[0]
        set_para_format(para, space_before=1, space_after=1,
                        align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0)
        # 支持表头内的显式换行（\n），用于「个人贡献\n（%）」这类长表头，
        # 让折行落在语义边界上，而不是被自动折成「个人贡 / 献」。
        run = None
        for seg_i, seg in enumerate(text.split("\n")):
            if seg_i:
                run.add_break(WD_BREAK.LINE)
            run = para.add_run(seg)
            set_run_font(run, FONT_HEI, 9.5, bold=True, latin_font=FONT_TNR)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_repeat_header(table.rows[0])

    # 数据行
    # 版式规则：首列是「项目 / 类别 / 编号」这类短标签，一律居中，保证各表
    # 首列对齐方式一致；其余宽列（说明性文字）左对齐，窄列居中。若只按宽度
    # 判断，表 2-1 首列 3.8cm 居中、表 2-2 首列 4.2cm 左对齐，同一页相邻两
    # 张表的首列就会不一致。
    col_align = [
        (WD_ALIGN_PARAGRAPH.LEFT if w >= 4.0 else WD_ALIGN_PARAGRAPH.CENTER)
        if c_i > 0 else WD_ALIGN_PARAGRAPH.CENTER
        for c_i, w in enumerate(widths)
    ]
    for row_data in rows:
        cells = table.add_row().cells
        for c_i, text in enumerate(row_data):
            cell = cells[c_i]
            cell.text = ""
            para = cell.paragraphs[0]
            set_para_format(para, space_before=1, space_after=1,
                            align=col_align[c_i], line_spacing=1.0)
            set_run_font(para.add_run(text), FONT_SONG, 9.5,
                         latin_font=FONT_TNR)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    # 列宽（单元格级，确保与 tblGrid 一致）
    for c_i, w in enumerate(widths):
        for row in table.rows:
            row.cells[c_i].width = Cm(w)

    # 数据行禁止跨页断开，避免一格文字被切成两半（见表 2-1「内存」行）
    for row in table.rows[1:]:
        set_row_cant_split(row)

    # 短表（数据行 ≤ 8）整表保持同页；长表（如 18 行的逐类指标表）允许跨页，
    # 否则会被整块推到下一页，在上一页留下大片空白。
    if len(rows) <= 8:
        keep_table_together(table)

    set_table_three_line(table)

    # 表后空隙
    p = doc.add_paragraph()
    set_para_format(p, space_after=6, line_spacing=1.0)


def set_page_number_start(section, start=1):
    """让本节的页码从 start 开始重新编号。"""
    sect_pr = section._sectPr
    pg_num = sect_pr.find(qn("w:pgNumType"))
    if pg_num is None:
        pg_num = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num)
    pg_num.set(qn("w:start"), str(start))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build(out_path):
    doc = Document()

    # 页面设置 A4（封面节）
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.17)
    section.right_margin = Cm(3.17)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.75)

    # 默认样式
    style = doc.styles["Normal"]
    style.font.name = FONT_TNR
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_SONG)

    # ---- 页眉（对齐 03 模板：页眉两端对齐 + 横线，页脚为空）----
    add_header(section, COVER["header_left"], COVER["header_right"])

    # ---- 封面 ----
    build_cover(doc)

    # ---- 正文：新建一节（页眉继承封面节，页脚保持为空）----
    body = doc.add_section(WD_SECTION.NEW_PAGE)
    body.page_width = Cm(21.0)
    body.page_height = Cm(29.7)
    body.top_margin = Cm(2.54)
    body.bottom_margin = Cm(2.54)
    body.left_margin = Cm(3.17)
    body.right_margin = Cm(3.17)
    body.header_distance = Cm(1.5)
    body.footer_distance = Cm(1.75)

    # 正文标题行（对齐模板第 2 页顶部）
    p = doc.add_paragraph()
    set_para_format(p, space_after=18, align=WD_ALIGN_PARAGRAPH.CENTER,
                    line_spacing=1.5)
    set_run_font(p.add_run("《机器学习期末答辩》总结报告"), FONT_HEI, 18, bold=True)

    stats = {"fig": 0, "tbl": 0, "code": 0}
    for el in CONTENT:
        kind = el[0]
        if kind == "h1":
            render_heading(doc, el[1], 1)
        elif kind == "h2":
            render_heading(doc, el[1], 2)
        elif kind == "h3":
            render_heading(doc, el[1], 3)
        elif kind == "p":
            render_paragraph(doc, el[1], indent=True)
        elif kind == "pn":
            render_paragraph(doc, el[1], indent=False)
        elif kind == "bullet":
            render_bullet(doc, el[1])
        elif kind == "code":
            render_code(doc, el[1])
            stats["code"] += 1
        elif kind == "fig":
            render_figure(doc, el[1], el[2], el[3])
            stats["fig"] += 1
        elif kind == "tbl":
            render_table(doc, el[1])
            stats["tbl"] += 1
        elif kind == "pb":
            add_page_break(doc)
        else:
            raise ValueError(f"未知元素类型: {kind}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    doc.save(out_path)
    return stats


def main():
    parser = argparse.ArgumentParser(description="生成课程设计总结报告 .docx")
    parser.add_argument(
        "--out",
        default="artifacts/course_design/课程设计总结报告_中药材图像分类.docx",
        help="输出路径")
    args = parser.parse_args()

    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(PROJECT_ROOT, out_path)

    stats = build(out_path)

    size_kb = os.path.getsize(out_path) / 1024
    print("=" * 66)
    print("生成成功")
    print(f"  路径: {out_path}")
    print(f"  大小: {size_kb:,.1f} KB")
    print(f"  插图: {stats['fig']} 张")
    print(f"  表格: {stats['tbl']} 张")
    print(f"  代码块: {stats['code']} 段")
    print("=" * 66)


if __name__ == "__main__":
    main()
