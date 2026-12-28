"""
Building blocks of the HTML reports: page style, text, formulas, tables and charts.
They are used by the validation report and by the calibration report.
"""
import io
import re
import html
import base64
from functools import lru_cache
import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

BLUE, INK, GREY = "#257de0", "#191919", "#666666"
STATUS_SYMBOLS = {"PASS": "✓", "FAIL": "✗", "WARNING": "!", "INFO": "i", "SKIPPED": "–"}

STYLE = """
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 16px; color: #191919; background: #ffffff; max-width: 860px; margin: 0 auto; padding: 24px; line-height: 1.6; }
h1 { font-size: 30px; margin-bottom: 4px; } h2 { font-size: 25px; margin-top: 72px; border-bottom: 2px solid #191919; padding-bottom: 6px; } h3 { font-size: 19px; margin: 0 0 14px; }
section { margin: 36px 0 52px; } a { color: inherit; text-decoration-color: #c2c2c2; }
.label { font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #666666; margin: 18px 0 2px; } p { margin: 6px 0; }
.equation { text-align: center; margin: 16px 0; overflow-x: auto; } .math { overflow: visible; fill: currentColor; } nobr { white-space: nowrap; }
code { background: #f3f3f3; padding: 1px 4px; border-radius: 3px; font-size: 14px; }
table { border-collapse: collapse; font-size: 14px; width: 100%; } .scroll { overflow-x: auto; margin: 8px 0; }
th, td { text-align: left; padding: 5px 9px; border-bottom: 1px solid #e7e7e7; vertical-align: top; } th { color: #666666; font-weight: 600; }
td.number, th.number { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.status { font-weight: 600; white-space: nowrap; } .PASS { color: #006c10; } .FAIL { color: #c02a2b; } .WARNING { color: #8a5a00; } .INFO, .SKIPPED { color: #666666; }
.verdict { font-size: 18px; border-left: 5px solid; padding: 8px 14px; background: #f9f9f9; }
.overview td, .overview th { padding: 3px 9px; } .overview .chapter td { font-weight: 600; padding-top: 14px; }
.small { font-size: 14px; color: #666666; overflow-wrap: anywhere; } .charts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-top: 12px; } .charts img { width: 100%; }
@media (max-width: 760px) { .charts { grid-template-columns: 1fr; } }
@media print { body { max-width: none; padding: 0; font-size: 12px; } h2 { break-before: page; } h3, .label { break-after: avoid; } tr, img, .equation { break-inside: avoid; } }
"""

# Text

@lru_cache(maxsize=None)
def write_formula(formula: str, size: float) -> str:
    """Draws a LaTeX formula as an SVG image that is part of the page, so that the report needs no other files."""
    path = TextPath((0, 0), f"${formula}$", size=size, prop=FontProperties(math_fontfamily="stix"))
    box = path.get_extents()
    commands = {1: "M", 2: "L", 3: "Q", 4: "C", 79: "Z"}
    shape = "".join(commands[code] + ("" if code == 79 else " ".join(f"{value:.2f}" for value in points * np.tile([1, -1], len(points) // 2)))
                    for points, code in path.iter_segments(simplify=False))
    return (f'<svg class="math" role="img" aria-label="{html.escape(formula)}" width="{box.width:.2f}" height="{box.height:.2f}" '
            f'style="vertical-align:{box.y0:.2f}px" viewBox="{box.x0:.2f} {-box.y1:.2f} {box.width:.2f} {box.height:.2f}"><path d="{shape}"/></svg>')


def write_line(text: str) -> str:
    """Converts a line of text with $formulas$, `code` and **bold** words to HTML."""
    parts = re.split(r"(\(?\$[^$]+\$[.,;:)]*)", text) # Punctuation stays on the same line as its formula
    for i, part in enumerate(parts):
        if i % 2 == 1:
            before, formula, after = part.split("$")
            parts[i] = f"<nobr>{before}{write_formula(formula, 17)}{after}</nobr>"
        else:
            part = re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(part))
            parts[i] = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", part)
    return "".join(parts)


def write_text(text: str) -> str:
    """Converts paragraphs, $$equations$$ (with an optional label in front), lists (lines that start with -) and tables (lines that start with |) to HTML."""
    blocks = []
    for block in text.strip().split("\n\n"):
        lines = [line.strip() for line in block.split("\n")]
        if block.endswith("$$"):
            label, formula, _ = " ".join(lines).split("$$")
            formula = formula.replace(r"\frac", r"\dfrac") # Large fractions
            blocks.append(f'<div class="equation">{label}&ensp;{write_formula(formula, 20)}</div>')
        elif block.startswith("- "):
            items = " ".join(lines)[2:].split(" - ")
            blocks.append("<ul>" + "".join(f"<li>{write_line(item)}</li>" for item in items) + "</ul>")
        elif block.startswith("| "):
            rows = [line.strip("| ").split(" | ") for line in lines]
            blocks.append("<table>" + "".join("<tr>" + "".join(f"<td>{write_line(cell)}</td>" for cell in row) + "</tr>" for row in rows) + "</table>")
        else:
            blocks.append(f"<p>{write_line(' '.join(lines))}</p>")
    return "".join(blocks)


def write_table(header: list, rows: list) -> str:
    """HTML table. Numbers are right-aligned. Cells that start with "<" are already HTML."""
    def is_number(value):
        return isinstance(value, (int, float, np.number))

    def cell(tag, value, align_right):
        if isinstance(value, (float, np.floating)):
            text = f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
        else:
            text = str(value)
        text = text if text.startswith("<") else html.escape(text)
        return f'<{tag} class="number">{text}</{tag}>' if align_right else f"<{tag}>{text}</{tag}>"
    body = "".join("<tr>" + "".join(cell("td", value, is_number(value)) for value in row) + "</tr>" for row in rows)
    head = "".join(cell("th", name, is_number(value)) for name, value in zip(header, rows[0]))
    return f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>'


def write_status(status: str) -> str:
    return f'<span class="status {status}">{STATUS_SYMBOLS[status]} {status}</span>'


# Charts

def new_chart(title: str, x_label: str, y_label: str) -> tuple:
    figure = Figure(figsize=(6, 3.8), layout="constrained")
    axes = figure.add_subplot()
    axes.set_title(title, loc="left", fontsize=12, color=INK)
    axes.set_xlabel(x_label, color=GREY, fontsize=11)
    axes.set_ylabel(y_label, color=GREY, fontsize=11)
    axes.grid(color="#e7e7e7", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=GREY, labelsize=10)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#c2c2c2")
    return figure, axes


def write_chart(figure: Figure, description: str) -> str:
    """Chart as an image inside the HTML page, so that the report is a single file."""
    if len(figure.axes[0].get_legend_handles_labels()[1]) > 1:
        figure.legend(loc="outside lower center", ncols=2, fontsize=10, frameon=False, labelcolor=GREY)
    file = io.BytesIO()
    figure.savefig(file, format="svg")
    return f'<img alt="{html.escape(description)}" src="data:image/svg+xml;base64,{base64.b64encode(file.getvalue()).decode()}">'
