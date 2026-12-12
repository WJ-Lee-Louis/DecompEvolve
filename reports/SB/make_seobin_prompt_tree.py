from pathlib import Path

EDGES = [
    (0, 1, 5), (1, 2, 16), (1, 3, 18), (1, 4, 24), (1, 5, 39),
    (5, 6, 55), (5, 7, 61), (5, 8, 71), (8, 9, 73), (8, 10, 76),
    (8, 11, 84), (7, 12, 85), (8, 13, 88), (8, 14, 90), (12, 15, 91),
    (12, 16, 106), (14, 17, 109), (14, 18, 114), (16, 19, 115),
    (18, 20, 117), (18, 21, 142), (19, 22, 151), (19, 23, 154),
    (23, 24, 157), (23, 25, 159), (23, 26, 163), (24, 27, 167),
    (24, 28, 170), (24, 29, 181), (24, 30, 186), (25, 31, 215),
    (25, 32, 222), (25, 33, 223), (25, 34, 225), (23, 35, 237),
    (23, 36, 240), (34, 37, 245),
]

SCORES = {
    0: .70, 1: .70, 2: .70, 3: .75, 4: .80, 5: .70, 6: .80,
    7: .80, 8: .70, 9: .75, 10: .70, 11: .80, 12: .75, 13: .80,
    14: .75, 15: .80, 16: .70, 17: .80, 18: .85, 19: .80, 20: .70,
    21: .70, 22: .80, 23: .85, 24: .85, 25: .80, 26: .75, 27: .75,
    28: .70, 29: .65, 30: .80, 31: .80, 32: .75, 33: .85, 34: .75,
    35: .65, 36: .70,
}

CHILDREN = {i: [] for i in range(38)}
ITER = {0: 0}
for parent, child, iteration in EDGES:
    CHILDREN[parent].append(child)
    ITER[child] = iteration

BEST_PATH = {0, 1, 5, 7, 12, 16, 19}
COLORS = {0.65: "#f4b6b6", 0.70: "#e8eef2", 0.75: "#c5e4c7", 0.80: "#79c77f", 0.85: "#2d873b"}
WIDTH, NODE_W, NODE_H, X_GAP, Y_GAP = 1800, 158, 66, 22, 88

def leaves(node):
    if not CHILDREN[node]:
        return [node]
    result = []
    for child in CHILDREN[node]:
        result.extend(leaves(child))
    return result

leaf_order = leaves(0)
y_by_leaf = {node: 105 + i * Y_GAP for i, node in enumerate(leaf_order)}
depth = {0: 0}
queue = [0]
while queue:
    node = queue.pop(0)
    for child in CHILDREN[node]:
        depth[child] = depth[node] + 1
        queue.append(child)
y_by_node = {}
for n in range(38):
    descendants = leaves(n)
    y_by_node[n] = sum(y_by_leaf[x] for x in descendants) / len(descendants)
x_by_node = {n: 210 + depth[n] * (NODE_W + X_GAP) for n in range(38)}

height = max(2200, 120 + len(leaf_order) * Y_GAP)
svg = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<style>
  .title {{ font: 700 25px Arial, sans-serif; fill: #1f2937; }}
  .subtitle {{ font: 14px Arial, sans-serif; fill: #4b5563; }}
  .node-title {{ font: 700 13px Arial, sans-serif; fill: #111827; }}
  .node-text {{ font: 12px Arial, sans-serif; fill: #111827; }}
  .edge {{ fill: none; stroke: #b7c2cc; stroke-width: 1.4; }}
  .edge-best {{ fill: none; stroke: #176b2b; stroke-width: 3.5; }}
  .legend {{ font: 12px Arial, sans-serif; fill: #374151; }}
</style>
<text x="{WIDTH/2}" y="35" text-anchor="middle" class="title">GEPA 프롬프트 진화 트리 · seobin-gepa-nano-1800-s42</text>
<text x="{WIDTH/2}" y="58" text-anchor="middle" class="subtitle">노드: 후보 번호 / validation 점수 / 생성 반복 · 왼쪽에서 오른쪽으로 프롬프트가 진화함</text>
''']

# Legend
svg.append('<rect x="18" y="82" width="145" height="210" rx="10" fill="#fff" stroke="#cbd5e1"/>')
svg.append('<text x="31" y="105" class="node-title">Validation 점수</text>')
for i, score in enumerate([.65, .70, .75, .80, .85]):
    y = 120 + i * 31
    svg.append(f'<rect x="30" y="{y}" width="72" height="24" rx="8" fill="{COLORS[score]}" stroke="#64748b"/>')
    svg.append(f'<text x="66" y="{y+16}" text-anchor="middle" class="legend">{score:.2f}</text>')
svg.append('<line x1="31" y1="286" x2="75" y2="286" class="edge-best"/>')
svg.append('<text x="83" y="290" class="legend">최종 best 계보</text>')

# Edges first so nodes sit on top.
for parent, child, iteration in EDGES:
    x1, y1 = x_by_node[parent] + NODE_W / 2, y_by_node[parent]
    x2, y2 = x_by_node[child] - NODE_W / 2, y_by_node[child]
    cls = "edge-best" if parent in BEST_PATH and child in BEST_PATH else "edge"
    mid = (x1 + x2) / 2
    svg.append(f'<path d="M {x1} {y1} C {mid} {y1}, {mid} {y2}, {x2} {y2}" class="{cls}"/>')

for node in range(38):
    x = x_by_node[node] - NODE_W / 2
    y = y_by_node[node] - NODE_H / 2
    score = SCORES.get(node)
    fill = COLORS.get(score, "#f3f4f6")
    stroke = "#176b2b" if node in BEST_PATH else "#64748b"
    sw = 3 if node in BEST_PATH else 1.2
    score_text = f"val {score:.2f}" if score is not None else "val 미기록"
    iter_text = "초기 후보" if node == 0 else f"반복 {ITER[node]}"
    svg.append(f'<rect x="{x}" y="{y}" width="{NODE_W}" height="{NODE_H}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    svg.append(f'<text x="{x+NODE_W/2}" y="{y+20}" text-anchor="middle" class="node-title">후보 {node}{" (최종 best)" if node == 19 else ""}</text>')
    svg.append(f'<text x="{x+NODE_W/2}" y="{y+38}" text-anchor="middle" class="node-text">{score_text}</text>')
    svg.append(f'<text x="{x+NODE_W/2}" y="{y+54}" text-anchor="middle" class="node-text">{iter_text}</text>')

svg.append(f'<text x="18" y="{height-42}" class="subtitle">총 1,800 metric calls · 생성 후보 38개 · 최종 validation best: 후보 19 (0.80) · 최종 test: 24/30 (0.80)</text>')
svg.append(f'<text x="18" y="{height-20}" class="subtitle">참고: 후보 37은 반복 245에 마지막으로 생성됐지만 validation 점수 기록이 없어 회색으로 표시했습니다.</text>')
svg.append('</svg>')

Path(__file__).with_name('seobin_prompt_evolution_tree.svg').write_text('\n'.join(svg), encoding='utf-8')
print(Path(__file__).with_name('seobin_prompt_evolution_tree.svg'))
