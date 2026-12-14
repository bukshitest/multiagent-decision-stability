"""Three-row illustration of Section 7.1 (rounded collective rows and three source assessments).

Run from the repository root:  python section_7_1/three_row_example.py
Uses the functions of section_6_12/sim.py and data/three_row_example.csv.
"""
import csv, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'section_6_12'))
import sim

ALTS, SRCS, CRIT = ['K13', 'K04', 'K03'], ['ANA-1', 'ANA-2', 'ANA-3'], ['C1', 'C2', 'C3']
out = {}

# (a) rounded collective rows
Z = np.array([[0.289, 0.806, 0.753], [0.378, 0.612, 0.279], [0.104, 0.388, 0.261]])
U = sim.utilities(Z); a = int(np.argmax(U)); s = np.sort(U)[::-1]
margin = s[0] - s[1]
out['utilities'] = dict(zip(ALTS, np.round(U, 4).tolist()))
out['winner'] = ALTS[a]; out['margin'] = round(float(margin), 4)
out['prop4_radius'] = float(margin / (4 * sim.LAM.max()))
gap = lambda r: sim.max_gap(np.clip(Z - r, 0, 1), np.clip(Z + r, 0, 1), a)
lo, hi = 0.0, 0.5
for _ in range(80):
    mid = (lo + hi) / 2
    if gap(mid) >= 0: hi = mid
    else: lo = mid
out['first_loss_radius'] = round(hi, 8)

# (b) three source assessments, K13 fixed as candidate
F0 = np.zeros((3, 3, 3))
with open(os.path.join(ROOT, 'data', 'three_row_example.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        F0[SRCS.index(r['source_id']), ALTS.index(r['alternative_id']), CRIT.index(r['criterion_id'])] = float(r['normalized_score'])
def common(E):
    L, H = sim.label_box(F0, np.full(3, E))
    return None if (L > H).any() else round(float(sim.max_gap(L, H, 0)), 4)
out['common_budget_gap'] = {E: common(E) for E in (0.20, 0.21, 0.25)}
out['count_h2_E025_gap'] = {d: (lambda g: None if g[0] is None else [round(float(g[0]), 4), g[1]])(sim.count_gap(F0, d, 0.25, 2, 0))
                            for d in (0.17, 0.20)}
print(json.dumps(out, indent=1, default=float))
