#!/usr/bin/env python3
"""Convert the markdown research paper draft into a Word .docx with embedded images."""

import re
from pathlib import Path
from typing import Optional

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Cm, Inches, Pt, RGBColor

PROJECT_ROOT = Path("/Users/namita/College/SEM7/nosql/project")
DRAFT_MD = PROJECT_ROOT / "paper" / "research_paper_draft.md"
OUTPUT_DOCX = PROJECT_ROOT / "Research_Paper_Methodology_and_Results.docx"

doc = Document()

# ---------------------------------------------------------------------------
# Document-wide styling
# ---------------------------------------------------------------------------

# Margins
for section in doc.sections:
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)

# Default font
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# Heading styles
for level, size, bold in [(1, 18, True), (2, 15, True), (3, 13, True), (4, 12, True)]:
    s = doc.styles[f"Heading {level}"]
    s.font.name = "Calibri"
    s.font.size = Pt(size)
    s.font.bold = bold
    s.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)


def add_centered_image(path: Path, width_inches: float = 6.0, caption: Optional[str] = None):
    """Embed an image centred on the page, with an optional italic caption beneath."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width_inches))
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cap.add_run(caption)
        cr.italic = True
        cr.font.size = Pt(9)
        cr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def add_md_image_block(image_path: str, alt_text: Optional[str] = None, width_inches: float = 6.0):
    """Handle a standalone image line in the markdown draft.

    The draft uses ![alt](path) on its own line; we extract the path and embed it.
    """
    p = PROJECT_ROOT / image_path
    if not p.exists():
        # Insert a placeholder note if the file is missing
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run(f"[Image not found: {image_path}]")
        run.italic = True
        run.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
        return
    add_centered_image(p, width_inches=width_inches, caption=(alt_text or None))


def add_h1(text: str):
    h = doc.add_heading(text, level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return h


def add_h2(text: str):
    h = doc.add_heading(text, level=2)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return h


def add_h3(text: str):
    h = doc.add_heading(text, level=3)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return h


def add_paragraph(text: str, bold: bool = False, italic: bool = False, justify: bool = True):
    p = doc.add_paragraph()
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    return p


def add_bullet(text: str, level: int = 0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.6 + 0.6 * level)
    run = p.add_run(text)
    return p


def add_table_from_pipes(rows: list[list[str]]):
    """Render a markdown pipe table as a styled Word table."""
    if not rows:
        return
    cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.style = "Light Grid Accent 1"
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r_idx, row in enumerate(rows):
        for c_idx in range(cols):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            value = row[c_idx] if c_idx < len(row) else ""
            para = cell.paragraphs[0]
            run = para.add_run(value)
            if r_idx == 0:
                run.bold = True
                run.font.size = Pt(10)
            else:
                run.font.size = Pt(10)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    # Spacer after the table
    doc.add_paragraph()


def parse_pipe_table(lines: list[str]) -> list[list[str]]:
    """Parse a markdown pipe-table block into rows of cells."""
    rows = []
    for line in lines:
        if not line.strip().startswith("|"):
            continue
        # Skip separator lines like |---|---|---|
        if re.match(r"^\|[\s\-:|]+\|$", line.strip()):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


# ---------------------------------------------------------------------------
# Parse the markdown draft and emit Word content
# ---------------------------------------------------------------------------

text = DRAFT_MD.read_text()
lines = text.split("\n")

i = 0
n = len(lines)

# Title page
title_line_idx = -1
for idx, ln in enumerate(lines):
    if ln.startswith("# Fleet Nexus"):
        title_line_idx = idx
        break

# Title
if title_line_idx >= 0:
    title_text = lines[title_line_idx].lstrip("# ").strip()
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = t.add_run(title_text)
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    doc.add_paragraph()

i = title_line_idx + 1

# Skip the italic metadata block (starts with "**Authors:**") until we hit "---"
while i < n and not lines[i].strip().startswith("---"):
    if lines[i].strip():
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run(lines[i].strip())
        run.italic = True
        run.font.size = Pt(11)
    i += 1
doc.add_paragraph()

# Skip the "---" line
while i < n and lines[i].strip().startswith("---"):
    i += 1


def handle_inline_formatting(paragraph, text: str):
    """Add a run into paragraph, parsing **bold**, *italic*, and `code` markers."""
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        chunk = m.group(0)
        if chunk.startswith("**"):
            r = paragraph.add_run(chunk[2:-2])
            r.bold = True
        elif chunk.startswith("*"):
            r = paragraph.add_run(chunk[1:-1])
            r.italic = True
        elif chunk.startswith("`"):
            r = paragraph.add_run(chunk[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def emit_paragraph(line: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    handle_inline_formatting(p, line)
    return p


while i < n:
    raw = lines[i]
    line = raw.rstrip()
    stripped = line.strip()

    if not stripped:
        doc.add_paragraph()
        i += 1
        continue

    # Heading detection
    if stripped.startswith("## "):
        add_h2(stripped[3:].strip())
        i += 1
        continue
    if stripped.startswith("### "):
        add_h3(stripped[4:].strip())
        i += 1
        continue
    if stripped.startswith("#### "):
        add_h3(stripped[5:].strip())
        i += 1
        continue
    if stripped.startswith("# "):
        add_h1(stripped[2:].strip())
        i += 1
        continue

    # Horizontal rule
    if stripped == "---":
        p = doc.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pBdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), "999999")
        pBdr.append(bottom)
        pPr.append(pBdr)
        i += 1
        continue

    # Image line
    img_match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
    if img_match:
        alt = img_match.group(1)
        path = img_match.group(2)
        # Default width depends on whether the image is alone or paired side-by-side
        add_md_image_block(path, alt_text=alt if alt else None, width_inches=6.0)
        i += 1
        continue

    # Pipe table block
    if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
        block = []
        while i < n and lines[i].strip().startswith("|"):
            block.append(lines[i])
            i += 1
        rows = parse_pipe_table(block)
        add_table_from_pipes(rows)
        continue

    # Bulleted list
    if re.match(r"^[-*]\s+", stripped):
        bullet_text = re.sub(r"^[-*]\s+", "", stripped)
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.left_indent = Cm(0.8)
        handle_inline_formatting(p, bullet_text)
        i += 1
        continue

    # Numbered list
    if re.match(r"^\d+\.\s+", stripped):
        item = re.sub(r"^\d+\.\s+", "", stripped)
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.left_indent = Cm(0.8)
        handle_inline_formatting(p, item)
        i += 1
        continue

    # Default: paragraph
    emit_paragraph(stripped)
    i += 1


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

doc.save(str(OUTPUT_DOCX))
print(f"Wrote: {OUTPUT_DOCX}")