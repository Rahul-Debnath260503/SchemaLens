from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


HEADING_SIZES = {
    1: 20,
    2: 16,
    3: 14,
    4: 12,
    5: 11,
    6: 10,
}


@dataclass(frozen=True)
class MarkdownTable:
    headers: List[str]
    rows: List[List[str]]


def _set_run_font(run, *, name: str, size: int, bold: bool = False, italic: bool = False, color: Optional[str] = None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = __import__("docx.shared").shared.RGBColor.from_string(color)


def _add_hyperlink(paragraph, text: str, url: str, style_name: str = "Hyperlink"):
    part = paragraph.part
    r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    new_run.append(r_pr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)

    # Apply visible hyperlink styling through a normal run as well for compatibility.
    run = paragraph.add_run("")
    run.style = style_name
    return run


def _configure_document(doc: Document):
    styles = doc.styles

    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    for i in range(1, 7):
        style_name = f"Heading {i}"
        if style_name in styles:
            style = styles[style_name]
            style.font.name = "Calibri"
            style.font.size = Pt(HEADING_SIZES[i])
            style.font.bold = True

    if "Hyperlink" not in styles:
        hyperlink = styles.add_style("Hyperlink", WD_STYLE_TYPE.CHARACTER)
        hyperlink.font.name = "Calibri"
        hyperlink.font.size = Pt(11)
        hyperlink.font.color.rgb = __import__("docx.shared").shared.RGBColor(0x05, 0x63, 0xC1)
        hyperlink.font.underline = True

    if "Code Block" not in styles:
        code = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
        code.font.name = "Consolas"
        code.font.size = Pt(10)

    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)


def _parse_inline_segments(text: str) -> List[Tuple[str, str, dict]]:
    """Return a list of (kind, value, style) fragments.

    kind can be: text, bold, italic, code, link.
    """
    segments: List[Tuple[str, str, dict]] = []
    pattern = re.compile(
        r"(`[^`]+`|\*\*[^*]+\*\*|__[^_]+__|\*[^*]+\*|_[^_]+_|\[[^\]]+\]\([^)]+\))"
    )
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            segments.append(("text", text[pos:match.start()], {}))
        token = match.group(0)
        if token.startswith("`"):
            segments.append(("code", token[1:-1], {}))
        elif token.startswith("**") and token.endswith("**"):
            segments.append(("bold", token[2:-2], {}))
        elif token.startswith("__") and token.endswith("__"):
            segments.append(("bold", token[2:-2], {}))
        elif token.startswith("*") and token.endswith("*"):
            segments.append(("italic", token[1:-1], {}))
        elif token.startswith("_") and token.endswith("_"):
            segments.append(("italic", token[1:-1], {}))
        elif token.startswith("["):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token).groups()
            segments.append(("link", label, {"url": url}))
        pos = match.end()
    if pos < len(text):
        segments.append(("text", text[pos:], {}))
    return segments


def _add_inline_text(paragraph, text: str):
    for kind, value, meta in _parse_inline_segments(text):
        if not value:
            continue
        if kind == "link":
            _add_hyperlink(paragraph, value, meta["url"])
            continue
        run = paragraph.add_run(value)
        if kind == "bold":
            run.bold = True
        elif kind == "italic":
            run.italic = True
        elif kind == "code":
            run.font.name = "Consolas"
            run.font.size = Pt(10)
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        else:
            run.font.name = "Calibri"
            run.font.size = Pt(11)


def _is_heading(line: str) -> Optional[Tuple[int, str]]:
    match = re.match(r"^(#{1,6})\s+(.*)$", line)
    if not match:
        return None
    return len(match.group(1)), match.group(2).strip()


def _is_ul_item(line: str) -> Optional[Tuple[int, str]]:
    match = re.match(r"^(\s*)([-*+])\s+(.*)$", line)
    if not match:
        return None
    return len(match.group(1)), match.group(3).strip()


def _is_ol_item(line: str) -> Optional[Tuple[int, str]]:
    match = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", line)
    if not match:
        return None
    return len(match.group(1)), match.group(3).strip()


def _is_hr(line: str) -> bool:
    return bool(re.match(r"^\s*([-*_])(\s*\1){2,}\s*$", line))


def _parse_table(lines: Sequence[str], start_index: int) -> Optional[Tuple[MarkdownTable, int]]:
    if start_index + 1 >= len(lines):
        return None
    header_line = lines[start_index].strip()
    separator_line = lines[start_index + 1].strip()
    if "|" not in header_line or "|" not in separator_line:
        return None
    if not re.match(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$", separator_line):
        return None

    headers = [cell.strip() for cell in header_line.strip("|").split("|")]
    rows: List[List[str]] = []
    i = start_index + 2
    while i < len(lines):
        current = lines[i].strip()
        if not current or "|" not in current:
            break
        rows.append([cell.strip() for cell in current.strip("|").split("|")])
        i += 1
    return MarkdownTable(headers=headers, rows=rows), i


def _apply_table_style(table):
    table.style = "Table Grid"
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.space_before = Pt(0)
                for run in paragraph.runs:
                    run.font.name = "Calibri"
                    run.font.size = Pt(10)


def _add_table(doc: Document, md_table: MarkdownTable):
    table = doc.add_table(rows=1, cols=len(md_table.headers))
    hdr = table.rows[0].cells
    for idx, header in enumerate(md_table.headers):
        p = hdr[idx].paragraphs[0]
        run = p.add_run(header)
        run.bold = True
        run.font.name = "Calibri"
        run.font.size = Pt(10)
    for row_values in md_table.rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row_values[: len(md_table.headers)]):
            p = cells[idx].paragraphs[0]
            _add_inline_text(p, value)
    _apply_table_style(table)


def convert_markdown_to_docx(md_path: Path, docx_path: Optional[Path] = None) -> Path:
    md_path = Path(md_path).expanduser().resolve()
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")
    if md_path.suffix.lower() != ".md":
        raise ValueError("Input file must have a .md extension")

    if docx_path is None:
        docx_path = md_path.with_suffix(".docx")
    else:
        docx_path = Path(docx_path).expanduser().resolve()

    doc = Document()
    _configure_document(doc)

    lines = md_path.read_text(encoding="utf-8-sig").splitlines()
    i = 0
    in_code_block = False
    code_lines: List[str] = []
    paragraph = None

    while i < len(lines):
        line = lines[i].rstrip("\n")

        if line.strip().startswith("```"):
            if in_code_block:
                p = doc.add_paragraph(style="Code Block")
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(3)
                for code_line in code_lines or [""]:
                    run = p.add_run(code_line)
                    run.font.name = "Consolas"
                    run.font.size = Pt(10)
                    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
                    run.add_break()
                code_lines = []
                in_code_block = False
            else:
                in_code_block = True
            i += 1
            continue

        if in_code_block:
            code_lines.append(line)
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        if _is_hr(line):
            doc.add_paragraph().add_run().add_break()
            i += 1
            continue

        table_candidate = _parse_table(lines, i)
        if table_candidate:
            md_table, next_index = table_candidate
            _add_table(doc, md_table)
            i = next_index
            continue

        heading = _is_heading(line)
        if heading:
            level, text = heading
            p = doc.add_paragraph(style=f"Heading {level}")
            _add_inline_text(p, text)
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            i += 1
            continue

        ul_item = _is_ul_item(line)
        if ul_item:
            indent_level, text = ul_item
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Inches(0.25 + (indent_level / 2.0) * 0.25)
            p.paragraph_format.space_after = Pt(0)
            _add_inline_text(p, text)
            i += 1
            continue

        ol_item = _is_ol_item(line)
        if ol_item:
            indent_level, text = ol_item
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.left_indent = Inches(0.25 + (indent_level / 2.0) * 0.25)
            p.paragraph_format.space_after = Pt(0)
            _add_inline_text(p, text)
            i += 1
            continue

        blockquote = re.match(r"^\s*>\s?(.*)$", line)
        if blockquote:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.right_indent = Inches(0.15)
            p.paragraph_format.space_after = Pt(4)
            _add_inline_text(p, blockquote.group(1))
            i += 1
            continue

        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        _add_inline_text(p, line.strip())
        i += 1

    # Apply global spacing to normal paragraphs.
    for p in doc.paragraphs:
        if p.style.name == "Normal":
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15

    doc.save(docx_path)
    return docx_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a Markdown file to a styled Word document."
    )
    parser.add_argument("input_md", help="Path to the input .md file")
    parser.add_argument(
        "-o",
        "--output",
        help="Optional output .docx path. Defaults to the same name as the input file.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output = convert_markdown_to_docx(Path(args.input_md), Path(args.output) if args.output else None)
    print(f"Created Word file: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
