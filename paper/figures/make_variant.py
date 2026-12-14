"""Draw the variant-synthesis example (training problem 57 -> synthetic variant -2) as SVG and PDF.

Standard library only. Usage (from the repository root):
    python3 paper/figures/make_variant.py
Sources: data/industryor_optimind/datasets_IndustryOR_OptiMind_int.csv (index 57),
         results/luxia/luxia-261213-g51low-400b/v2/synthetic.jsonl (index -2, its diagnosis).
Outputs paper/figures/variant_example.{svg,pdf} and variant_example_preview.png.
"""

from __future__ import annotations

from pathlib import Path

from figkit import (BLUE_HEAD, BLUE_LINE, GREEN, GREY, INK, NAVY, ORANGE, ORANGE_BG, ORANGE_HEAD, ORANGE_LINE,
                    RED, Canvas, export)

HERE = Path(__file__).resolve().parent
W, H = 1000, 352
c = Canvas(W, H)
CW, CH, Y = 284, 262, 14
XS = [14, 358, 702]


def rows(x, y, items, size=12.5, step=19.5):
    for k, (s, col, wt) in enumerate(items):
        c.text(x, y + k * step, s, size, color=col, weight=wt)


# 1 source problem
x = XS[0]
c.card(x, Y, CW, CH, "Training problem (#57)", BLUE_HEAD, BLUE_LINE, "1", NAVY)
rows(x + 16, Y + 54, [
    ("A farm of 120 acres: apples $A$, pears $P$,", INK, "normal"),
    ("oranges $O$, lemons $L$", INK, "normal"),
    ("profit / acre: 2000, 1800, 2200, 3000", INK, "normal"),
    ("$A$ ≥ 2$P$,   $A$ ≥ 3$L$", INK, "normal"),
    ("if lemons are grown: $O$ = 2$L$", INK, "normal"),
    ("at most two fruit types", INK, "normal"),
])
c.rect(x + 12, Y + 180, CW - 24, 66, fill="#fbeaea", stroke="none", rx=6)
c.text(x + 22, Y + 200, "Solver: $O$ = 80, $L$ = 40  →  296,000", 12.5, color=RED, weight="bold")
c.text(x + 22, Y + 220, "Reference answer: 264,000", 12.5, color=INK)
c.text(x + 22, Y + 238, "(oranges only: 120 × 2200)", 11.5, color=GREY)

# 2 diagnosis
x = XS[1]
c.card(x, Y, CW, CH, "Error decomposition", ORANGE_HEAD, ORANGE_LINE, "2", ORANGE)
items = [("stage", "constraints"),
         ("evidence", "the plan has $A$ = 0, $L$ = 40, but"),
         ("", "$A$ ≥ 3$L$ requires 0 ≥ 120: infeasible"),
         ("mechanism", "lemons need both apples and"),
         ("", "oranges: three types, so no lemons"),
         ("check", "test each crop mix against every"),
         ("", "linking constraint, esp. when one"),
         ("", "side is zero and the other positive")]
for k, (lab, val) in enumerate(items):
    yy = Y + 56 + k * 19.5 + (8 if k >= 3 else 0) + (8 if k >= 5 else 0)
    if lab:
        c.text(x + 16, yy, lab, 11.5, color=ORANGE, weight="bold")
    c.text(x + 88, yy, val, 12, color=INK)
c.rect(x + 12, Y + 226, CW - 24, 24, fill=ORANGE_BG, stroke="none", rx=6)
c.text(x + CW / 2, Y + 243, "status: grounded, modelable", 12, "middle", ORANGE, "bold")

# 3 variant
x = XS[2]
c.card(x, Y, CW, CH, "Synthetic variant (−2)", ORANGE_HEAD, ORANGE_LINE, "3", ORANGE)
rows(x + 16, Y + 54, [
    ("A farm of **160** acres: apples, pears,", INK, "normal"),
    ("oranges, lemons", INK, "normal"),
    ("profit / acre: **1900**, **1700**, **2300**, **3200**", INK, "normal"),
    ("$A$ ≥ 2$P$,   $A$ ≥ **4**$L$", INK, "normal"),
    ("if lemons are grown: $O$ = **3**$L$", INK, "normal"),
    ("at most two fruit types", INK, "normal"),
])
c.rect(x + 12, Y + 180, CW - 24, 66, fill="#eaf5ee", stroke="none", rx=6)
c.text(x + 22, Y + 200, "Certified answer: 368,000", 12.5, color=GREEN, weight="bold")
c.text(x + 22, Y + 220, "(oranges only: 160 × 2300)", 11.5, color=GREY)
c.text(x + 22, Y + 238, "same structure, new numbers", 11.5, color=GREY, style="italic")

# arrows between cards
for i, lab in ((0, "diagnose"), (1, "author")):
    x1 = XS[i] + CW + 4
    x2 = XS[i + 1] - 6
    c.path(f"M{x1} {Y + CH / 2} H{x2}", stroke=ORANGE, sw=2, head="ho")
    c.text((x1 + x2) / 2, Y + CH / 2 - 9, lab, 10.5, "middle", ORANGE, "bold")

# discriminativeness strip
c.rect(14, Y + CH + 18, W - 28, 46, fill="#f7f7f5", stroke="#d9d9d4", sw=1.2, rx=8)
c.text(W / 2, Y + CH + 46, "Repeating the diagnosed mistake on the variant ($O$ = 120, $L$ = 40) gives **404,000 ≠ 368,000**,"
       " so a correct score shows that the mistake was avoided.", 13, "middle", INK)

export(c.svg({"ho": ORANGE}), HERE / "variant_example", W, H)
