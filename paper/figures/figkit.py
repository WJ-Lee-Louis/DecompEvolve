"""Small SVG toolkit shared by the paper's hand-drawn figures (standard library only).

Text markup understood by `Canvas.text`:
    _{x}   subscript          **x**  bold in the accent colour
    $x$    italic             @X@    math font (calligraphic letters)
"""

from __future__ import annotations

import subprocess
from html import escape
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
MATH = "'STIX Two Math', 'Cambria Math', 'STIX Two Text', serif"

INK = "#1f2a36"
GREY = "#5f6b78"
NAVY = "#3d5a78"
BLUE_BG = "#eef3f8"
BLUE_LINE = "#b9c7d6"
BLUE_HEAD = "#dce6f1"
ORANGE = "#c8552b"
ORANGE_BG = "#fdf2ea"
ORANGE_LINE = "#e3a37f"
ORANGE_HEAD = "#fbe0cf"
RED = "#c0392b"
GREEN = "#2e8b57"


def rich(s: str, accent: str = ORANGE) -> str:
    out, i = [], 0
    while i < len(s):
        if s.startswith("_{", i):
            j = s.index("}", i)
            out.append(f'<tspan font-size="0.7em" dy="0.3em">{escape(s[i + 2:j])}</tspan><tspan dy="-0.3em">​</tspan>')
            i = j + 1
        elif s.startswith("**", i):
            j = s.index("**", i + 2)
            out.append(f'<tspan font-weight="bold" fill="{accent}">{escape(s[i + 2:j])}</tspan>')
            i = j + 2
        elif s[i] == "$":
            j = s.index("$", i + 1)
            out.append(f'<tspan font-style="italic">{escape(s[i + 1:j])}</tspan>')
            i = j + 1
        elif s[i] == "@":
            j = s.index("@", i + 1)
            out.append(f'<tspan font-family="{MATH}">{escape(s[i + 1:j])}</tspan>')
            i = j + 1
        else:
            j = i
            while j < len(s) and s[j] not in "$@" and not s.startswith("_{", j) and not s.startswith("**", j):
                j += 1
            out.append(escape(s[i:j]))
            i = j
    return "".join(out)


class Canvas:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.parts = w, h, []

    def add(self, s: str):
        self.parts.append(s)

    def text(self, x, y, s, size=13, anchor="start", color=INK, weight="normal", style="normal", mono=False):
        fam = "Menlo, 'Courier New', monospace" if mono else SANS
        self.add(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}" font-style="{style}">{rich(s)}</text>')

    def rect(self, x, y, w, h, fill="white", stroke=INK, sw=1.2, rx=0, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}" fill-opacity="{opacity}"{d}/>')

    def line(self, x1, y1, x2, y2, stroke=INK, sw=1.2, dash=None, cap="round"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}" '
                 f'stroke-linecap="{cap}"{d}/>')

    def path(self, d, stroke=INK, sw=1.6, dash=None, head=None, fill="none"):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#{head})"' if head else ""
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" '
                 f'stroke-linecap="round"{da}{mk}/>')

    def circle(self, cx, cy, r, fill="white", stroke=INK, sw=1.2):
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def badge(self, cx, cy, label, fill):
        self.circle(cx, cy, 12, fill=fill, stroke="white", sw=2)
        self.text(cx, cy + 4.5, label, 12.5, "middle", "white", "bold")

    def card(self, x, y, w, h, title, head, line, num=None, num_fill=NAVY, shadow=True):
        if shadow:
            self.rect(x + 2.5, y + 3, w, h, fill="#000", stroke="none", sw=0, rx=9, opacity=0.08)
        self.rect(x, y, w, h, fill="white", stroke=line, sw=1.5, rx=9)
        self.add(f'<path d="M{x + 0.75} {y + 30} V{y + 9} Q{x + 0.75} {y + 0.75} {x + 9} {y + 0.75} '
                 f'H{x + w - 9} Q{x + w - 0.75} {y + 0.75} {x + w - 0.75} {y + 9} V{y + 30} Z" fill="{head}"/>')
        self.line(x, y + 30, x + w, y + 30, stroke=line, sw=1.2)
        self.text(x + w / 2, y + 20, title, 13.5, "middle", INK, "bold")
        if num:
            self.badge(x + 4, y + 3, num, num_fill)

    def svg(self, markers: dict[str, str]) -> str:
        defs = "".join(
            f'<marker id="{k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" '
            f'orient="auto-start-reverse"><path d="M0 0.8 L10 5 L0 9.2 z" fill="{c}"/></marker>'
            for k, c in markers.items())
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}"><defs>{defs}</defs>'
                f'<rect width="{self.w}" height="{self.h}" fill="white"/>' + "".join(self.parts) + "</svg>\n")


def export(svg: str, stem: Path, w: int, h: int):
    """Write stem.svg, stem.pdf (vector, via headless Chrome) and stem_preview.png."""
    stem.with_suffix(".svg").write_text(svg, encoding="utf-8")
    html = stem.parent / f"_{stem.name}_print.html"
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>@page{{size:{w}px {h}px;margin:0}}"
                    f"html,body{{margin:0;padding:0}}svg{{display:block}}</style></head><body>{svg}</body></html>",
                    encoding="utf-8")
    try:
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={stem.with_suffix('.pdf')}", html.as_uri()], check=True, capture_output=True)
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}",
                        "--force-device-scale-factor=2", f"--screenshot={stem.parent / (stem.name + '_preview.png')}",
                        html.as_uri()], check=True, capture_output=True)
    finally:
        html.unlink()
    print("wrote", stem.with_suffix(".svg"), stem.with_suffix(".pdf"))
