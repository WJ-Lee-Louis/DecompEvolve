"""Draw the candidate lineage trees of the 400-rollout Luxia runs as SVG, then PDF via headless Chrome.

Standard library only. Usage (from the repository root):
    python3 paper/figures/make_lineage.py [run_dir]
run_dir defaults to results/luxia/luxia-261213-g51low-400b. Outputs
paper/figures/lineage_{v2,gepa}.{svg,pdf}.

x is the GEPA iteration at which a candidate was accepted, each row is one candidate in
depth-first order, and an edge joins a candidate to its parent. The lineage of the final
instruction is drawn in the accent colour. For DecompEvolve, a candidate whose minibatch
contained a synthetic problem has a dashed outline and the synthetic problem's id.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
INK, GREY, LIGHT, ACCENT, SYN = "#1a1a1a", "#6b6b6b", "#d9d9d9", "#1f5aa6", "#c0632b"

ROW, LEFT, RIGHT, TOP, BOTTOM = 30, 64, 250, 34, 46
NODE_W, NODE_H = 58, 20


def candidates(run: Path):
    """Return (nodes, final index); each node has parent, iteration, val, words, synthetic."""
    result = json.loads((run / "optimization.json").read_text())
    log = (run / "optimizer/run_log.txt").read_text()
    born = {int(m.group(2)): int(m.group(1))
            for m in re.finditer(r"Iteration (\d+): New program candidate index: (\d+)", log)}
    pool = {}
    if (run / "pool_batches.jsonl").exists():
        # The sampler counts iterations from 0; GEPA's log counts from 1.
        for line in (run / "pool_batches.jsonl").read_text().splitlines():
            entry = json.loads(line)
            pool[entry["iteration"] + 1] = entry["selected"]
    nodes = []
    for i, (cand, parent) in enumerate(zip(result["candidates"], result["parents"])):
        iteration = born.get(i, 0)
        nodes.append({
            "parent": parent[0], "iteration": iteration,
            "val": result["val_aggregate_scores"][i],
            "words": len(cand["instructions"].split()),
            "synthetic": pool.get(iteration) if i else None,
        })
    return nodes, result["best_idx"]


def order(nodes):
    children = {i: [] for i in range(len(nodes))}
    for i, node in enumerate(nodes):
        if node["parent"] is not None:
            children[node["parent"]].append(i)
    rows, stack = [], [0]
    while stack:
        i = stack.pop()
        rows.append(i)
        stack.extend(sorted(children[i], key=lambda c: nodes[c]["iteration"], reverse=True))
    return rows


def draw(nodes, best, title, max_iter, out: Path):
    rows = order(nodes)
    row_of = {node: r for r, node in enumerate(rows)}
    lineage = {best}
    while nodes[min(lineage)]["parent"] is not None or 0 not in lineage:
        current = [i for i in lineage if nodes[i]["parent"] is not None and nodes[i]["parent"] not in lineage]
        if not current:
            break
        lineage.update(nodes[i]["parent"] for i in current)
    width = LEFT + RIGHT + 560
    height = TOP + BOTTOM + ROW * len(rows)
    span = width - LEFT - RIGHT

    def x(it):
        return LEFT + span * it / max_iter

    def y(i):
        return TOP + ROW * row_of[i] + ROW / 2

    parts = [f'<text x="{LEFT}" y="20" font-size="14" font-weight="bold" fill="{INK}">{escape(title)}</text>']
    for it in range(0, max_iter + 1, 5):
        parts.append(f'<line x1="{x(it):.1f}" y1="{TOP - 6}" x2="{x(it):.1f}" y2="{height - BOTTOM + 4}" '
                     f'stroke="{LIGHT}" stroke-width="0.8"/>')
        parts.append(f'<text x="{x(it):.1f}" y="{height - BOTTOM + 20}" font-size="11" fill="{GREY}" '
                     f'text-anchor="middle">{it}</text>')
    parts.append(f'<text x="{LEFT + span / 2:.1f}" y="{height - 8}" font-size="12" fill="{GREY}" '
                 f'text-anchor="middle">GEPA iteration at acceptance</text>')
    for i, node in enumerate(nodes):
        if node["parent"] is None:
            continue
        p = node["parent"]
        on = i in lineage and p in lineage
        color, width_ = (ACCENT, 2.4) if on else (GREY, 1.0)
        parts.append(f'<path d="M{x(nodes[p]["iteration"]) + NODE_W / 2:.1f} {y(p):.1f} '
                     f'H{x(node["iteration"]) - NODE_W / 2 - 10:.1f} V{y(i):.1f} H{x(node["iteration"]) - NODE_W / 2:.1f}" '
                     f'fill="none" stroke="{color}" stroke-width="{width_}"/>')
    for i, node in enumerate(nodes):
        cx, cy = x(node["iteration"]), y(i)
        on = i in lineage
        shade = int(255 - 150 * max(0.0, node["val"] - 0.5) / 0.4)
        fill = f"rgb({shade},{shade + (255 - shade) // 3},255)" if on else "white"
        stroke = SYN if node["synthetic"] is not None else (ACCENT if on else INK)
        dash = ' stroke-dasharray="4 2"' if node["synthetic"] is not None else ""
        parts.append(f'<rect x="{cx - NODE_W / 2:.1f}" y="{cy - NODE_H / 2:.1f}" width="{NODE_W}" height="{NODE_H}" '
                     f'rx="4" fill="{fill}" stroke="{stroke}" stroke-width="{1.8 if on else 1.1}"{dash}/>')
        parts.append(f'<text x="{cx:.1f}" y="{cy + 4:.1f}" font-size="11.5" text-anchor="middle" fill="{INK}" '
                     f'font-weight="{"bold" if i == best else "normal"}">#{i} · {round(node["val"] * 100)}</text>')
        note = f'{node["words"]} words'
        if node["synthetic"] is not None:
            note += f' · syn {node["synthetic"]}'
        parts.append(f'<text x="{width - RIGHT + 16}" y="{cy + 4:.1f}" font-size="11" fill="{GREY}">'
                     f'#{i}: parent {"–" if node["parent"] is None else "#" + str(node["parent"])}, {escape(note)}</text>')
    parts.append(f'<text x="{width - RIGHT + 16}" y="{TOP - 12}" font-size="11" fill="{GREY}">'
                 f'label: #id · validation %</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">'
           f'<rect width="{width}" height="{height}" fill="white"/>' + "".join(parts) + "</svg>\n")
    out.with_suffix(".svg").write_text(svg, encoding="utf-8")
    html = out.with_name(f"_{out.stem}_print.html")
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>@page{{size:{width}px {height}px;margin:0}}"
                    f"html,body{{margin:0;padding:0}}svg{{display:block}}</style></head><body>{svg}</body></html>",
                    encoding="utf-8")
    try:
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out.with_suffix('.pdf')}", html.as_uri()], check=True, capture_output=True)
    finally:
        html.unlink()
    print("wrote", out.with_suffix(".svg"), out.with_suffix(".pdf"))


ASCII = {"‘": "'", "’": "'", "“": '"', "”": '"', "—": "--", "–": "--",
         "−": "-", "≥": ">=", "≤": "<=", "×": "x", "→": "->", "…": "...",
         "Σ": "Sum", "·": "*", "≠": "!=", " ": " ", "⇒": "=>", "∈": " in "}
LATEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
         "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
         "<": r"\textless{}", ">": r"\textgreater{}", "*": r"$\ast$", "`": "'"}


def latex_text(text: str) -> str:
    """Typeset an instruction verbatim in meaning: ASCII-normalised, escaped, one line per source line."""
    text = "".join(ASCII.get(c, c) for c in text)
    if any(ord(c) > 127 for c in text):
        raise ValueError("unmapped non-ASCII character: " + repr({c for c in text if ord(c) > 127}))
    lines = []
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip(" "))
        body = "".join(LATEX.get(c, c) for c in line.strip())
        lines.append((rf"\hspace*{{{indent * 0.4:.1f}em}}" if indent else "") + body if body else "")
    paragraphs, current = [], []
    for line in lines:
        if line:
            current.append(line)
        elif current:
            paragraphs.append(r"\\".join(current))
            current = []
    if current:
        paragraphs.append(r"\\".join(current))
    return "\n\n".join(paragraphs)


def write_prompts(run: Path, arm: str, ids, out: Path):
    """Write the full text of the listed candidates as a LaTeX fragment for the appendix."""
    result = json.loads((run / "optimization.json").read_text())
    nodes, _ = candidates(run)
    blocks = [f"% Generated by paper/figures/make_lineage.py from {run.relative_to(ROOT)}; do not edit."]
    for i in ids:
        node = nodes[i]
        parent = "--" if node["parent"] is None else f"\\#{node['parent']}"
        blocks.append(
            rf"\paragraph{{Candidate \#{i}}} (parent {parent}, accepted at iteration {node['iteration']}, "
            rf"validation {round(node['val'] * 100)}\%, {node['words']} words)" + "\n"
            + r"\begin{quote}\footnotesize" + "\n"
            + latex_text(result["candidates"][i]["instructions"]) + "\n" + r"\end{quote}"
        )
    out.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    print("wrote", out)


LISTED = {"v2": (2, 6, 10, 11), "gepa": (1, 3)}


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/luxia/luxia-261213-g51low-400b"
    for arm, title in (("v2", "DecompEvolve (400 rollouts)"), ("gepa", "GEPA (400 rollouts)")):
        nodes, best = candidates(run / arm)
        max_iter = 5 * -(-max(n["iteration"] for n in nodes) // 5)
        draw(nodes, best, title, max_iter, HERE / f"lineage_{arm}")
        write_prompts(run / arm, arm, LISTED[arm], HERE.parent / "tables" / f"prompts_{arm}.tex")


if __name__ == "__main__":
    main()
