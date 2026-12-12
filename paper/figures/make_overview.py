"""Draw Figure 1 (DecompEvolve V2 overview) as SVG, then PDF/PNG via headless Chrome.

Standard library only. Usage (from the repository root):
    python3 paper/figures/make_overview.py
Outputs paper/figures/overview.{svg,pdf} and a preview PNG next to them.
"""

from __future__ import annotations

import subprocess
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

W, H = 900, 410
INK = "#1a1a1a"
GREY = "#6b6b6b"
ACCENT = "#9a3412"  # one restrained accent for what DecompEvolve adds
FILL = "#f3f3f1"
TEXT_FONT = "'STIX Two Text', 'Times New Roman', Times, serif"
MATH_FONT = "'STIX Two Math', 'STIX Two Text', serif"

parts: list[str] = []


def rich(s: str) -> str:
    """Tiny markup: _{x} subscript, $x$ italic, @X@ calligraphic (math font)."""
    out, i = [], 0
    while i < len(s):
        if s.startswith("_{", i):
            j = s.index("}", i)
            out.append(f'<tspan font-size="0.72em" dy="0.28em">{escape(s[i + 2:j])}</tspan>'
                       '<tspan dy="-0.28em">​</tspan>')
            i = j + 1
        elif s[i] == "$":
            j = s.index("$", i + 1)
            out.append(f'<tspan font-style="italic">{escape(s[i + 1:j])}</tspan>')
            i = j + 1
        elif s[i] == "@":
            j = s.index("@", i + 1)
            out.append(f'<tspan font-family="{MATH_FONT}">{escape(s[i + 1:j])}</tspan>')
            i = j + 1
        else:
            j = i
            while j < len(s) and s[j] not in "$@" and not s.startswith("_{", j):
                j += 1
            out.append(escape(s[i:j]))
            i = j
    return "".join(out)


def text(x, y, s, size=15, anchor="start", color=INK, weight="normal", style="normal", mono=False):
    fam = "Menlo, 'Courier New', monospace" if mono else TEXT_FONT
    parts.append(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}" font-style="{style}">{rich(s)}</text>')


def box(x, y, w, h, color=INK, fill="white", dash=None, width=1.1):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" '
                 f'stroke="{color}" stroke-width="{width}"{d}/>')


def path(d, color=INK, dash=None, width=1.1, head=True):
    dd = f' stroke-dasharray="{dash}"' if dash else ""
    mk = f' marker-end="url(#h{"a" if color == ACCENT else "k"})"' if head else ""
    parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dd}{mk}/>')


# ---------------------------------------------------------------- top band: GEPA
text(14, 22, "GEPA iteration (unchanged)", 14, color=GREY, style="italic")
TOP, TH = 52, 92

# candidate pool
box(14, TOP, 128, TH, fill=FILL)
text(78, TOP + 26, "Candidate pool @𝒫@", 15, "middle", weight="bold")
text(78, TOP + 50, "Pareto-sample", 14, "middle")
text(78, TOP + 69, "parent $π$_{p}", 14, "middle")

# minibatch with three slots
MX = 172
box(MX, TOP, 158, TH, fill=FILL)
text(MX + 79, TOP + 24, "Minibatch @ℬ@, $b$ = 3", 15, "middle", weight="bold")
for k, lab in enumerate(["E", "M", "H"]):
    sx = MX + 18 + k * 44
    if lab == "M":
        box(sx, TOP + 38, 34, 34, color=ACCENT, dash="3 2", width=1.4)
        text(sx + 17, TOP + 61, lab, 15, "middle", color=ACCENT)
    else:
        box(sx, TOP + 38, 34, 34)
        text(sx + 17, TOP + 61, lab, 15, "middle")

# solve and grade
SX = 360
box(SX, TOP, 150, TH, fill=FILL)
text(SX + 75, TOP + 26, "Solve and grade", 15, "middle", weight="bold")
text(SX + 75, TOP + 50, "$π$_{p} ⊕ $κ$  (no tools)", 14, "middle")
text(SX + 61, TOP + 74, "1", 15, "middle")
text(SX + 75, TOP + 74, "0", 15, "middle", color=ACCENT, weight="bold")
text(SX + 89, TOP + 74, "1", 15, "middle")

# reflect
RX = 540
box(RX, TOP, 150, TH, fill=FILL)
text(RX + 75, TOP + 26, "Reflect and mutate", 15, "middle", weight="bold")
text(RX + 75, TOP + 50, "smallest conditional", 14, "middle")
text(RX + 75, TOP + 69, "edit → child $π$_{c}", 14, "middle")

# accept
AX = 720
box(AX, TOP, 166, TH, fill=FILL)
text(AX + 83, TOP + 26, "Accept if better", 15, "middle", weight="bold")
text(AX + 83, TOP + 50, "strictly, on the same @ℬ@;", 14, "middle")
text(AX + 83, TOP + 69, "then score on @𝒟@_{val} (20)", 14, "middle")

# arrows along the top band
for x0, x1 in [(142, MX), (MX + 158, SX), (SX + 150, RX), (RX + 150, AX)]:
    path(f"M{x0} {TOP + TH / 2} H{x1 - 2}")
# loop back to the pool
path(f"M{AX + 83} {TOP} V{TOP - 16} H78 V{TOP - 2}", color=INK)
text((AX + 83 + 78) / 2, TOP - 21, "add $π$_{c} to the pool; repeat until the rollout budget $B$ = 1,800 is spent",
     12.5, "middle", color=GREY)

# ---------------------------------------------------------------- bottom band: additions
BY = 196
parts.append(f'<line x1="14" y1="{BY - 18}" x2="886" y2="{BY - 18}" stroke="#c9c9c9" stroke-width="0.8"/>')
text(14, BY, "Added by DecompEvolve", 14, color=ACCENT, style="italic")

# diagnosis card
DX, DY, DW, DH = 275, BY + 16, 240, 160
box(DX, DY, DW, DH, color=ACCENT)
text(DX + 12, DY + 22, "Diagnose the failed item", 15, color=ACCENT, weight="bold")
text(DX + 12, DY + 40, "same nano model, low effort", 12.5, color=GREY)
rows = [
    ("status", "grounded"),
    ("stage", "constraints"),
    ("evidence", "wrote $x$_{A} ≥ 4; period A is"),
    ("", "also covered by starts in D"),
    ("check", "mark the periods each start"),
    ("", "covers, incl. wrap-around"),
]
for k, (key, val) in enumerate(rows):
    yy = DY + 62 + k * 16.5
    text(DX + 12, yy, key, 12.5, color=GREY, style="italic")
    text(DX + 66, yy, val, 13)

# solve -> diagnose (failed item)
path(f"M{SX + 75} {TOP + TH} V{DY - 2}", color=ACCENT)
text(SX + 81, TOP + TH + 22, "wrong: 25 vs. 16", 12.5, color=ACCENT)
# diagnose -> reflect
path(f"M{DX + DW} {DY + 30} H{RX + 75} V{TOP + TH + 2}", color=ACCENT)
text(RX + 81, TOP + TH + 22, "diagnosis joins the reflection input", 12.5, color=ACCENT)

# author card
UX, UW = 625, 155
UY = DY + 52
box(UX, UY, UW, DH - 52, color=ACCENT)
text(UX + 10, UY + 22, "Author a variant", 15, color=ACCENT, weight="bold")
text(UX + 10, UY + 40, "gpt-5.4, one call", 12.5, color=GREY)
text(UX + 10, UY + 60, "same structure, new data", 12.5)
text(UX + 10, UY + 77, "demands (6, 2, 4, 5)", 13)
text(UX + 10, UY + 95, "self-solved answer 22", 13)
# diagnose -> author
path(f"M{DX + DW} {UY + 30} H{UX - 2}", color=ACCENT)
text((DX + DW + UX) / 2, UY + 9, "if grounded and", 12, "middle", color=ACCENT)
text((DX + DW + UX) / 2, UY + 23, "modelable", 12, "middle", color=ACCENT)

# synthetic pool
PX, PW = 800, 86
box(PX, UY, PW, DH - 52, color=ACCENT, fill="#fbf4ef")
text(PX + PW / 2, UY + 22, "Synthetic", 15, "middle", color=ACCENT, weight="bold")
text(PX + PW / 2, UY + 40, "pool @𝒮@", 15, "middle", color=ACCENT, weight="bold")
text(PX + PW / 2, UY + 62, "kept for the", 12.5, "middle")
text(PX + PW / 2, UY + 78, "whole run", 12.5, "middle")
path(f"M{UX + UW} {UY + 30} H{PX - 2}", color=ACCENT)

# pool -> later minibatch (M slot)
SLOT_X = MX + 18 + 44 + 17
path(f"M{PX + PW / 2} {UY + DH - 52} V{H - 12} H{SLOT_X} V{TOP + 74}", color=ACCENT, dash="5 3")
text(26, H - 52, "in a later iteration, with probability", 13, color=ACCENT)
text(26, H - 33, "$p$_{t} = min(0.5, $bk$_{t} / ($N$ + $k$_{t}))", 13, color=ACCENT)
text(26, H - 18, "a variant replaces its source's slot", 12.5, color=GREY)

# ---------------------------------------------------------------- assemble
defs = (f'<defs>'
        f'<marker id="hk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0 1 L10 5 L0 9 z" fill="{INK}"/></marker>'
        f'<marker id="ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0 1 L10 5 L0 9 z" fill="{ACCENT}"/></marker></defs>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'{defs}<rect width="{W}" height="{H}" fill="white"/>' + "".join(parts) + "</svg>\n")

out_svg = HERE / "overview.svg"
out_svg.write_text(svg, encoding="utf-8")

html = HERE / "_overview_print.html"
html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>@page{{size:{W}px {H}px;margin:0}}"
                f"html,body{{margin:0;padding:0}}svg{{display:block}}</style></head><body>{svg}</body></html>",
                encoding="utf-8")
try:
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE / 'overview.pdf'}", html.as_uri()],
                   check=True, capture_output=True)
    preview = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "overview_preview.png"
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}",
                    "--force-device-scale-factor=2", f"--screenshot={preview}", html.as_uri()],
                   check=True, capture_output=True)
finally:
    html.unlink()
print("wrote", out_svg, HERE / "overview.pdf")
