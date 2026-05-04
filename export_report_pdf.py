from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Image, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer


ROOT = Path(__file__).resolve().parent
REPORT_PATH = ROOT / "REPORT.md"
OUTPUT_PATH = ROOT / "REPORT.pdf"


def build_styles() -> StyleSheet1:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            textColor=colors.HexColor("#172033"),
            alignment=TA_CENTER,
            spaceAfter=16,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#51607a"),
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#1f3a5f"),
            spaceBefore=12,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#2d4f7c"),
            spaceBefore=8,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName="Times-Roman",
            fontSize=10.5,
            leading=15,
            alignment=TA_JUSTIFY,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBullet",
            parent=styles["BodyText"],
            fontName="Times-Roman",
            fontSize=10.5,
            leading=14,
            leftIndent=14,
            firstLineIndent=0,
            alignment=TA_LEFT,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="FigureCaption",
            parent=styles["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=9.5,
            leading=12,
            textColor=colors.HexColor("#4d5d78"),
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=10,
        )
    )
    return styles


def inline_markup(text: str) -> str:
    escaped = html.escape(text.strip())
    escaped = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', escaped)
    return escaped


def add_cover(story: list, title: str, styles: StyleSheet1) -> None:
    story.append(Spacer(1, 1.7 * inch))
    story.append(Paragraph(inline_markup(title), styles["ReportTitle"]))
    story.append(
        Paragraph(
            "Compiled from the project report with formatted text, styled headings, and embedded figures.",
            styles["ReportSubtitle"],
        )
    )
    story.append(Spacer(1, 0.2 * inch))
    story.append(HRFlowable(width="65%", thickness=1.1, color=colors.HexColor("#97a6bf")))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("Adaptive Model Expansion in Heterogeneous Federated Learning", styles["ReportSubtitle"]))
    story.append(PageBreak())


def add_figure(story: list, caption: str, image_path: Path, styles: StyleSheet1) -> None:
    if not image_path.exists():
        story.append(Paragraph(inline_markup(f"Figure missing: {caption}"), styles["ReportBody"]))
        return

    img = Image(str(image_path))
    max_width = 6.5 * inch
    max_height = 8.2 * inch
    width, height = img.imageWidth, img.imageHeight
    scale = min(max_width / width, max_height / height, 1.0)
    img.drawWidth = width * scale
    img.drawHeight = height * scale
    img.hAlign = "CENTER"

    story.append(Spacer(1, 0.08 * inch))
    story.append(img)
    story.append(Paragraph(inline_markup(caption), styles["FigureCaption"]))


def flush_paragraph(buffer: list[str], story: list, styles: StyleSheet1) -> None:
    if not buffer:
        return
    paragraph = " ".join(part.strip() for part in buffer if part.strip())
    if paragraph:
        story.append(Paragraph(inline_markup(paragraph), styles["ReportBody"]))
    buffer.clear()


def flush_bullets(items: list[str], story: list, styles: StyleSheet1) -> None:
    if not items:
        return
    story.append(
        ListFlowable(
            [ListItem(Paragraph(inline_markup(item), styles["ReportBullet"])) for item in items],
            bulletType="bullet",
            start="circle",
            leftIndent=8,
        )
    )
    story.append(Spacer(1, 0.04 * inch))
    items.clear()


def flush_numbered(items: list[str], story: list, styles: StyleSheet1) -> None:
    if not items:
        return
    story.append(
        ListFlowable(
            [ListItem(Paragraph(inline_markup(item), styles["ReportBullet"])) for item in items],
            bulletType="1",
            leftIndent=10,
        )
    )
    story.append(Spacer(1, 0.04 * inch))
    items.clear()


def markdown_to_story(markdown_text: str, styles: StyleSheet1) -> list:
    story: list = []
    lines = markdown_text.splitlines()
    title = "Report"
    paragraph_buffer: list[str] = []
    bullet_items: list[str] = []
    numbered_items: list[str] = []

    image_pattern = re.compile(r"!\[(.*?)\]\((.*?)\)")
    numbered_pattern = re.compile(r"^\d+\.\s+(.*)")

    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        lines = lines[1:]

    add_cover(story, title, styles)

    for raw_line in lines:
        stripped = raw_line.strip()

        image_match = image_pattern.fullmatch(stripped)
        if image_match:
            flush_paragraph(paragraph_buffer, story, styles)
            flush_bullets(bullet_items, story, styles)
            flush_numbered(numbered_items, story, styles)
            caption = image_match.group(1).strip() or "Figure"
            image_path = (ROOT / image_match.group(2).strip()).resolve()
            add_figure(story, caption, image_path, styles)
            continue

        if not stripped:
            flush_paragraph(paragraph_buffer, story, styles)
            flush_bullets(bullet_items, story, styles)
            flush_numbered(numbered_items, story, styles)
            continue

        if stripped.startswith("## "):
            flush_paragraph(paragraph_buffer, story, styles)
            flush_bullets(bullet_items, story, styles)
            flush_numbered(numbered_items, story, styles)
            story.append(Paragraph(inline_markup(stripped[3:]), styles["SectionHeading"]))
            continue

        if stripped.startswith("### "):
            flush_paragraph(paragraph_buffer, story, styles)
            flush_bullets(bullet_items, story, styles)
            flush_numbered(numbered_items, story, styles)
            story.append(Paragraph(inline_markup(stripped[4:]), styles["SubHeading"]))
            continue

        if stripped.startswith("- "):
            flush_paragraph(paragraph_buffer, story, styles)
            flush_numbered(numbered_items, story, styles)
            bullet_items.append(stripped[2:].strip())
            continue

        numbered_match = numbered_pattern.match(stripped)
        if numbered_match:
            flush_paragraph(paragraph_buffer, story, styles)
            flush_bullets(bullet_items, story, styles)
            numbered_items.append(numbered_match.group(1).strip())
            continue

        flush_bullets(bullet_items, story, styles)
        flush_numbered(numbered_items, story, styles)
        paragraph_buffer.append(stripped)

    flush_paragraph(paragraph_buffer, story, styles)
    flush_bullets(bullet_items, story, styles)
    flush_numbered(numbered_items, story, styles)
    return story


def draw_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#5b6b86"))
    canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 0.55 * inch, f"{canvas.getPageNumber()}")
    canvas.restoreState()


def main() -> None:
    styles = build_styles()
    markdown_text = REPORT_PATH.read_text(encoding="utf-8")
    story = markdown_to_story(markdown_text, styles)
    doc = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=A4,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.75 * inch,
        title="Adaptive Model Expansion in Heterogeneous Federated Learning",
        author="OpenAI Codex",
    )
    doc.build(story, onFirstPage=draw_page_number, onLaterPages=draw_page_number)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
