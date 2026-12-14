"""Draw the method overview figure of DecompEvolve as SVG, then PDF via headless Chrome.

Standard library only. Usage (from the repository root):
    python3 paper/figures/make_overview.py
Outputs paper/figures/overview.{svg,pdf} and overview_preview.png.
Top: one GEPA iteration (unchanged). Bottom: the two steps DecompEvolve adds.
"""

from __future__ import annotations

from pathlib import Path

from figkit import (BLUE_BG, BLUE_HEAD, BLUE_LINE, GREEN, GREY, INK, NAVY, ORANGE, ORANGE_BG, ORANGE_HEAD,
                    ORANGE_LINE, RED, Canvas, export)

HERE = Path(__file__).resolve().parent
W, H = 1000, 530
c = Canvas(W, H)

CW, GAP, X0 = 168, 22, 36
XS = [X0 + i * (CW + GAP) for i in range(5)]
TY, TH = 82, 150          # top cards
BY, BH = 338, 166         # bottom cards
BX = [360, 583, 806]      # bottom card x (wider gaps for labels)


def doc(x, y, w=26, h=32, fill="white", stroke=NAVY, lines=4):
    c.add(f'<path d="M{x} {y} H{x + w - 7} L{x + w} {y + 7} V{y + h} H{x} Z" fill="{fill}" stroke="{stroke}" '
          f'stroke-width="1.3" stroke-linejoin="round"/>')
    for k in range(lines):
        c.line(x + 5, y + 10 + k * 5.5, x + w - 6 - (6 if k == lines - 1 else 0), y + 10 + k * 5.5, stroke=stroke, sw=1)


def check(x, y, color=GREEN):
    c.path(f"M{x - 6} {y} L{x - 2} {y + 4.5} L{x + 6.5} {y - 5}", stroke=color, sw=2.4)


def cross(x, y, color=RED, s=5):
    c.path(f"M{x - s} {y - s} L{x + s} {y + s} M{x + s} {y - s} L{x - s} {y + s}", stroke=color, sw=2.4)


# ------------------------------------------------------------------ panels
c.rect(12, 12, W - 24, 236, fill=BLUE_BG, stroke=BLUE_LINE, sw=1.4, rx=12)
c.rect(22, 20, 248, 26, fill="#dde7f2", stroke="none", rx=8)
c.text(34, 38, "GEPA iteration (unchanged)", 14.5, weight="bold", color=INK)
c.rect(12, 292, W - 24, 226, fill=ORANGE_BG, stroke=ORANGE_LINE, sw=1.6, rx=12, dash="7 5")
c.rect(22, 300, 222, 26, fill="#fbe3d4", stroke="none", rx=8)
c.text(34, 318, "Added by DecompEvolve", 14.5, weight="bold", color=ORANGE)

# ------------------------------------------------------------------ top cards
titles = ["Candidate Pool @𝒫@", "Minibatch", "Solve & Grade", "Reflect & Mutate", "Accept & Validate"]
caps = ["parent $π$_{p} from the pool", "3 training problems", "verifier: correct or not",
        "edit prompt → child $π$_{c}", "keep if better; score on @𝒟@_{val}"]
for i, x in enumerate(XS):
    c.card(x, TY, CW, TH, titles[i], BLUE_HEAD, BLUE_LINE, str(i + 1))
    c.text(x + CW / 2, TY + TH - 14, caps[i], 12, "middle", GREY)
    if i < 4:
        c.path(f"M{x + CW + 3} {TY + 78} H{x + CW + GAP - 4}", stroke=NAVY, sw=1.8, head="hn")

cy = TY + 72  # icon centre line
# 1 pool: document stack -> small tree
x = XS[0]
for k in range(3):
    doc(x + 22 + k * 6, cy - 22 + k * 5, fill="white")
c.path(f"M{x + 70} {cy} H{x + 86}", stroke=NAVY, sw=1.5, head="hn")
c.rect(x + 92, cy - 8, 16, 16, fill="#c9d7e6", stroke=NAVY, rx=3)
for dy in (-22, 0, 22):
    c.line(x + 108, cy, x + 124, cy + dy, stroke=NAVY, sw=1.2)
    c.rect(x + 124, cy + dy - 7, 14, 14, fill="#c9d7e6", stroke=NAVY, rx=3)
# 2 minibatch: E M H tiles, one failed
x = XS[1]
for k, lab in enumerate("EMH"):
    tx = x + 22 + k * 44
    if lab == "M":
        c.rect(tx - 4, cy - 24, 40, 48, fill="none", stroke=RED, sw=1.3, rx=7, dash="4 3")
        c.rect(tx, cy - 20, 32, 40, fill="#f8d7d3", stroke=RED, rx=5)
    else:
        c.rect(tx, cy - 20, 32, 40, fill="#e8eef5", stroke=NAVY, rx=5)
    c.text(tx + 16, cy + 6, lab, 16, "middle", INK, "bold")
c.circle(x + 98, cy + 22, 8, fill=RED, stroke="white", sw=1.5)
cross(x + 98, cy + 22, "white", 3.2)
# 3 scorecard
x = XS[2]
gx, gy = x + 34, cy - 28
c.rect(gx, gy, 100, 58, fill="white", stroke=INK, sw=1.4, rx=4)
c.line(gx, gy + 29, gx + 100, gy + 29, sw=1.1)
for k in (1, 2):
    c.line(gx + k * 33.3, gy, gx + k * 33.3, gy + 58, sw=1.1)
check(gx + 16.6, gy + 15); cross(gx + 50, gy + 15); check(gx + 83.3, gy + 15)
for k, v in enumerate("101"):
    c.text(gx + 16.6 + k * 33.3, gy + 50, v, 16, "middle", INK)
# 4 lightbulb -> pencil
x = XS[3]
bx, by = x + 52, cy - 6
c.circle(bx, by, 17, fill="#fde9a8", stroke="#b8860b", sw=1.5)
c.rect(bx - 8, by + 16, 16, 10, fill="#d9d9d9", stroke="#7a7a7a", rx=2)
c.path(f"M{bx - 5} {by + 6} L{bx} {by - 6} L{bx + 5} {by + 6}", stroke="#b8860b", sw=1.3)
for ang in (-60, -20, 20, 60):
    import math
    r1, r2 = 22, 28
    a = math.radians(ang - 90)
    c.line(bx + r1 * math.cos(a), by + r1 * math.sin(a), bx + r2 * math.cos(a), by + r2 * math.sin(a), stroke="#d4a017", sw=1.6)
c.path(f"M{x + 80} {cy} H{x + 98}", stroke=NAVY, sw=1.5, head="hn")
c.add(f'<g transform="translate({x + 122},{cy}) rotate(-45)">'
      f'<rect x="-24" y="-6" width="40" height="12" fill="#f4c27a" stroke="{INK}" stroke-width="1.3"/>'
      f'<rect x="-30" y="-6" width="7" height="12" fill="#e39a9a" stroke="{INK}" stroke-width="1.3"/>'
      f'<path d="M16 -6 L28 0 L16 6 Z" fill="#f6e3c3" stroke="{INK}" stroke-width="1.3"/>'
      f'<path d="M24 -2 L28 0 L24 2 Z" fill="{INK}"/></g>')
# 5 medal + bar chart
x = XS[4]
mx, my = x + 46, cy - 6
c.path(f"M{mx - 9} {my + 10} L{mx - 15} {my + 32} L{mx - 7} {my + 28} L{mx - 3} {my + 36} L{mx + 1} {my + 14}", stroke=NAVY, sw=1.2, fill="#c9d7e6")
c.path(f"M{mx + 9} {my + 10} L{mx + 15} {my + 32} L{mx + 7} {my + 28} L{mx + 3} {my + 36} L{mx - 1} {my + 14}", stroke=NAVY, sw=1.2, fill="#c9d7e6")
c.circle(mx, my, 17, fill="#e8eef5", stroke=NAVY, sw=1.6)
c.circle(mx, my, 11, fill="white", stroke=NAVY, sw=1.2)
check(mx, my, NAVY)
for k, hgt in enumerate((14, 22, 30, 40)):
    c.rect(x + 86 + k * 14, cy + 22 - hgt, 10, hgt, fill=["#c9d7e6", "#a9bfd6", "#f2c28b", "#86a5c4"][k], stroke=NAVY, sw=1)
c.line(x + 82, cy + 22, x + 146, cy + 22, stroke=NAVY, sw=1.3)
c.path(f"M{x + 86} {cy - 2} L{x + 108} {cy - 12} L{x + 120} {cy - 6} L{x + 142} {cy - 24}", stroke=ORANGE, sw=1.6, head="ho")

# return arrow
c.path(f"M{XS[4] + CW / 2} {TY - 1} V58 H{XS[0] + CW / 2} V{TY - 4}", stroke=NAVY, sw=1.8, head="hn")
c.text(W / 2 + 10, 53, "add the child to the pool and repeat until the rollout budget is spent", 12.5, "middle", GREY)

# ------------------------------------------------------------------ bottom cards
bt = ["Error Decomposition", "Variant Synthesis", "Practice Pool @𝒮@"]
bc = [("find the first wrong stage", "evidence · mechanism · check", "like a teacher's red pen"),
      ("same type, new numbers", "old mistake → new answer", "like a drill sheet"),
      ("kept for the whole run", "training problems only", "practice the weak type")]
for i, x in enumerate(BX):
    c.card(x, BY, CW, BH, bt[i], ORANGE_HEAD, ORANGE_LINE, "ABC"[i], ORANGE)
    c.text(x + CW / 2, BY + BH - 44, bc[i][0], 12, "middle", INK, "bold")
    c.text(x + CW / 2, BY + BH - 28, bc[i][1], 11, "middle", GREY)
    c.text(x + CW / 2, BY + BH - 11, bc[i][2], 11, "middle", ORANGE, style="italic")

ic = BY + 74
# A: solution sheet decomposed into stages, one flagged, with a magnifier
x = BX[0]
sx, sy = x + 14, ic - 34
c.rect(sx, sy, 92, 70, fill="white", stroke=NAVY, sw=1.3, rx=4)
stages = ["quantity", "variables", "constraints", "arithmetic"]
for k, s in enumerate(stages):
    yy = sy + 6 + k * 16
    bad = s == "constraints"
    c.rect(sx + 5, yy, 82, 12, fill="#f8d7d3" if bad else "#e8eef5", stroke=RED if bad else "none", sw=1, rx=2)
    c.text(sx + 10, yy + 9.5, s, 9.5, color=RED if bad else GREY, weight="bold" if bad else "normal")
    if not bad:
        check(sx + 80, yy + 6, GREEN)
c.circle(x + 128, ic + 4, 17, fill="white", stroke=INK, sw=2.4)
c.add(f'<circle cx="{x + 128}" cy="{ic + 4}" r="15" fill="#f8d7d3" fill-opacity="0.45"/>')
cross(x + 128, ic + 4, RED, 5)
c.line(x + 140, ic + 16, x + 151, ic + 28, stroke=INK, sw=5)
# B: source problem -> variant with new numbers
x = BX[1]
c.rect(x + 16, ic - 30, 52, 62, fill="white", stroke=NAVY, sw=1.3, rx=4)
c.text(x + 42, ic - 14, "farm", 10.5, "middle", GREY)
c.text(x + 42, ic + 3, "120 ac", 12, "middle", INK, "bold")
c.text(x + 42, ic + 20, "A ≥ 3L", 10.5, "middle", GREY)
c.path(f"M{x + 74} {ic} H{x + 92}", stroke=ORANGE, sw=1.8, head="ho")
c.rect(x + 98, ic - 30, 52, 62, fill="#fff6ef", stroke=ORANGE, sw=1.5, rx=4)
c.text(x + 124, ic - 14, "farm", 10.5, "middle", GREY)
c.text(x + 124, ic + 3, "160 ac", 12, "middle", ORANGE, "bold")
c.text(x + 124, ic + 20, "A ≥ 4L", 10.5, "middle", ORANGE, "bold")
# C: stack of practice cards
x = BX[2]
for k in range(3):
    px, py = x + 44 + k * 9, ic - 30 + k * 7
    c.rect(px, py, 62, 44, fill=["#fbe3d4", "#fdeee4", "white"][k], stroke=ORANGE, sw=1.3, rx=5)
c.text(x + 93, ic - 2, "variant", 11, "middle", ORANGE, "bold")
c.text(x + 93, ic + 13, "ans. certified", 9.5, "middle", GREY)

# ------------------------------------------------------------------ connections
a_top, a_mid = BY, BX[0] + CW / 2
c.path(f"M{a_mid + 36} {TY + TH + 3} V{a_top - 5}", stroke=RED, sw=1.9, head="hr")
c.text(a_mid + 28, 278, "failed problem", 12, "end", RED, "bold")
c.path(f"M{a_mid + 66} {a_top - 3} V266 H{XS[3] + CW / 2} V{TY + TH + 5}", stroke=ORANGE, sw=1.9, head="ho")
c.text(XS[3] + CW / 2 + 8, 272, "diagnosis joins the", 12, "start", ORANGE)
c.text(XS[3] + CW / 2 + 8, 287, "reflection input", 12, "start", ORANGE)
c.path(f"M{BX[0] + CW + 3} {BY + 74} H{BX[1] - 5}", stroke=ORANGE, sw=1.9, head="ho")
c.text((BX[0] + CW + BX[1]) / 2, BY + 66, "if", 11.5, "middle", ORANGE, "bold")
c.text((BX[0] + CW + BX[1]) / 2, BY + 92, "grounded", 11.5, "middle", ORANGE, "bold")
c.path(f"M{BX[1] + CW + 3} {BY + 74} H{BX[2] - 5}", stroke=ORANGE, sw=1.9, head="ho")
c.text((BX[1] + CW + BX[2]) / 2, BY + 66, "add", 11.5, "middle", ORANGE, "bold")
mid2 = XS[1] + CW / 2
c.path(f"M{BX[2] + CW / 2} {BY + BH + 2} V{H - 18} H{mid2} V{TY + TH + 5}", stroke=ORANGE, sw=1.7, dash="6 5", head="ho")
c.text(mid2 - 12, 372, "a variant replaces", 12.5, "end", ORANGE, "bold")
c.text(mid2 - 12, 389, "one slot of a later", 12.5, "end", ORANGE, "bold")
c.text(mid2 - 12, 406, "minibatch (prob. $p$_{t})", 12.5, "end", ORANGE, "bold")
c.text(mid2 - 12, 428, "same rollout budget", 11.5, "end", GREY, style="italic")

export(c.svg({"hn": NAVY, "ho": ORANGE, "hr": RED}), HERE / "overview", W, H)
