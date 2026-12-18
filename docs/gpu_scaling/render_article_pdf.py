"""Typeset the article on A4 with ReportLab and the PNGs from both figure scripts."""

from html import escape
from pathlib import Path
import re
from urllib.parse import quote

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/gpu_scaling_study.md"
OUTPUT = ROOT / "output/pdf/gpu-scaling-study.pdf"
WIDTH, HEIGHT = A4
LEFT = 47
COLUMN = WIDTH - 2 * LEFT
TOP, BOTTOM = HEIGHT - 67, 61
INK, TEAL, MUTED, LINE, PAPER = ("#142F40", "#006B62", "#405D70", "#CDDDDF", "#EFF5F4")
REPO = "https://github.com/semihguresci/gpu-memory-access-benchmark/blob/main/"


def register_fonts():
    system = Path("C:/Windows/Fonts")
    if system.exists():
        names = ("georgia", "georgiab", "georgiai", "georgiaz", "segoeui", "segoeuib")
    else:
        system = Path("/usr/share/fonts/truetype/dejavu")
        names = ("DejaVuSerif", "DejaVuSerif-Bold", "DejaVuSerif-Italic", "DejaVuSerif-BoldItalic",
                 "DejaVuSans", "DejaVuSans-Bold")
    for font, name in zip(("Text", "Strong", "Em", "Both", "UI", "Label"), names):
        pdfmetrics.registerFont(TTFont(font, str(system / (name + ".ttf"))))
    pdfmetrics.registerFontFamily("Text", normal="Text", bold="Strong", italic="Em", boldItalic="Both")


def inline(raw):
    def link(match):
        label, target = match.groups()
        if not target.startswith("https://"):
            local = (SOURCE.parent / target).resolve(strict=True)
            target = REPO + quote(local.relative_to(ROOT).as_posix())
        return f'<a color="{TEAL}" href="{target}"><u>{label}</u></a>'

    raw = re.sub(r"\[([^]]+)\]\(([^)]+)\)", link, escape(raw))
    raw = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", raw)
    return re.sub(r"\*([^*]+)\*", r"<i>\1</i>", raw)


def paragraph(content, font, size, leading, color=INK):
    return Paragraph(content, ParagraphStyle(font, fontName=font, fontSize=size, leading=leading,
                                             textColor=HexColor(color), splitLongWords=False))


def make_table(block, scale):
    cells = [[s.strip() for s in line.strip("|").split("|")] for line in block.splitlines()]
    del cells[1]
    columns = len(cells[0])
    if not all(len(c) == columns for c in cells):
        raise ValueError(f"Bad column count in {cells[0]}")
    # Reserve the longest label or value plus padding in every column.
    size = min(10.3, 10.1 * scale)
    padding = 5
    while size >= 7.5:
        widths = [max(pdfmetrics.stringWidth(text, "UI" if j else "Label", size)
                      for j, text in enumerate(column)) + 2 * padding for column in zip(*cells)]
        if sum(widths) <= COLUMN:
            break
        size -= .1
    else:
        raise ValueError(f"Table needs shorter labels: {cells[0]}")
    slack = (COLUMN - sum(widths)) / columns
    widths = [n + slack for n in widths]
    height = (21.5 if len(cells) >= 20 else 19.8) * scale
    table = Table(cells, colWidths=widths, rowHeights=[height + 3] + [height] * (len(cells) - 1))
    table.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Label", size, size * 1.17),
        ("FONT", (0, 1), (-1, -1), "UI", size, size * 1.17),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), padding), ("RIGHTPADDING", (0, 0), (-1, -1), padding),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.7),
        ("BACKGROUND", (0, 0), (-1, 0), HexColor(INK)), ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
        ("TEXTCOLOR", (0, 1), (-1, -1), HexColor(INK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#FFFFFF"), HexColor(PAPER)]),
        ("LINEBELOW", (0, -1), (-1, -1), .6, HexColor(LINE)),
    ]))
    return table


def content(blocks, scale):
    for i, block in enumerate(blocks):
        if block.startswith("# "):
            heading = escape(block[2:]).replace("takes nine uses", "<br/>takes nine uses")
            yield paragraph(heading, "Strong", 30 * scale, 35 * scale), 8
        elif block.startswith("## "):
            size = min(23 * scale, 22.8)
            size = min(size, COLUMN / pdfmetrics.stringWidth(block[3:], "Strong", 1) - .1)
            yield paragraph(escape(block[3:]), "Strong", size, 1.2 * size), 15
        elif block.startswith("### "):
            yield paragraph(escape(block[4:]), "Label", 13.4 * scale, 17.1 * scale, TEAL), 6
        elif block.startswith("|"):
            yield make_table(block, scale), 7
        elif block.startswith("!["):
            name = Path(block.split("](")[1].rstrip(")")).stem
            image = Image(str(ROOT / f"results/scaling-study/{name}.png"))
            width = COLUMN * min(1, scale)
            # Reading the source dimensions initializes ReportLab's lazy size.
            height = width * image.imageHeight / image.imageWidth
            image.drawWidth, image.drawHeight = width, height
            yield image, 4
        elif block.startswith(("*Table ", "*Figure ")):
            key, text = block.strip("*").split(". ", 1)
            title = f'<font name="Label" color="{TEAL}">{key}.</font>'
            yield paragraph(f"{title} {escape(text)}", "UI", 9.5 * scale, 12.6 * scale, MUTED), 12
        elif i == 1 and block.startswith("*") and not block.startswith("**"):
            subtitle = block.strip("*")
            size = min(12 * scale, (COLUMN - 2) / pdfmetrics.stringWidth(subtitle, "Label", 1))
            yield paragraph(escape(subtitle), "Label", size, 15.5 * scale, TEAL), 16
        else:
            yield paragraph(inline(block), "Text", 11.25 * scale, 16.25 * scale), 10


def fit_page(blocks):
    for percent in range(104, 79, -1):
        scale = percent / 100
        layout = []
        y = TOP
        for item, gap in content(blocks, scale):
            width, height = item.wrap(COLUMN, HEIGHT)
            y -= height
            layout.append((item, (WIDTH - width) / 2, y))
            y -= gap * scale
        if layout[-1][2] >= BOTTOM:
            return layout
    raise ValueError(f"Section does not fit on one page: {blocks[0]}")


def build():
    register_fonts()
    pages = SOURCE.read_text(encoding="utf-8").strip().split("\n\n---\n\n")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(OUTPUT), pagesize=A4, pageCompression=True)
    canvas.setCreator("GPU Memory Layout Playground")
    canvas.setAuthor("GPU Memory Layout Playground")
    canvas.setTitle(pages[0].splitlines()[0][2:])
    canvas.setSubject("Scaling twelve Vulkan compute algorithms on the RTX 2080 SUPER")
    for number, page in enumerate(pages, 1):
        blocks = page.split("\n\n")
        key = f"section-{number}"
        canvas.bookmarkPage(key)
        canvas.addOutlineEntry(blocks[0].lstrip("# "), key)
        canvas.setStrokeColor(HexColor(LINE))
        canvas.setLineWidth(.7)
        for y in (HEIGHT - 49, 45):
            canvas.line(LEFT, y, WIDTH - LEFT, y)
        canvas.setFillColor(HexColor(TEAL))
        canvas.setFont("Label", 9.1)
        canvas.drawString(LEFT, HEIGHT - 37, "VULKAN COMPUTE    /    GPU MEMORY LAYOUT PLAYGROUND")
        canvas.drawRightString(WIDTH - LEFT, 27, f"{number:02d}   /   {len(pages):02d}")
        canvas.setFillColor(HexColor(MUTED))
        canvas.setFont("UI", 9.1)
        canvas.drawRightString(WIDTH - LEFT, HEIGHT - 37, "RTX 2080 SUPER     /     18 DEC 2026")
        canvas.drawString(LEFT, 27, "Dataset size and GPU performance     /     Twelve experiments")
        for item, x, y in fit_page(blocks):
            item.drawOn(canvas, x, y)
        canvas.showPage()
    canvas.save()


if __name__ == "__main__":
    build()
