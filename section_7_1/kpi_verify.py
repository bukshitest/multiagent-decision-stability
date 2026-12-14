"""Full-roster interval verification on the anonymized KPI source matrices."""
import sys, json
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'section_6_12'))
import sim

F0 = np.load(sys.argv[1])
K, n, m = F0.shape
out = {}


def bisect(f, lo, hi, it=80):
    # smallest r in [lo,hi] with f(r) >= 0, assuming f nondecreasing
    for _ in range(it):
        mid = (lo + hi) / 2
        if f(mid) >= 0: hi = mid
        else: lo = mid
    return hi


def nd_set(A):
    return [x for x in range(len(A)) if not (((A >= A[x]).all(1) & (A > A[x]).any(1)).any())]


Fc = sim.consensus(F0)
mean = F0.mean(0); med = np.median(F0, 0)
code = lambda x: f'D{x+1:02d}'
for name, A in (('adaptive', Fc), ('mean', mean), ('median', med)):
    a = sim.select(A); U = sim.utilities(A); s = np.sort(U)[::-1]
    out[name] = dict(choice=code(a), U=round(float(U[a]), 5), margin=round(float(s[0] - s[1]), 5),
                     pareto=[code(x) for x in nd_set(A)],
                     top5=[code(x) for x in np.argsort(-U, kind='stable')[:5]])

# consensus iterations (replicate loop to count)
W = np.full((K, K), 1 / (K - 1)); np.fill_diagonal(W, 0); F = F0.copy(); wmin = min(0.05, 1 / (2 * (K - 1)))
spreads = []
for t in range(sim.CAP):
    sp = max(np.abs(F[i] - F[k]).max() for i in range(K) for k in range(K)); spreads.append(sp)
    if sp < sim.EPS: break
    D = np.array([[np.abs(F[i] - F[k]).mean() for k in range(K)] for i in range(K)])
    Wt = W * np.exp(-sim.ETA * D); np.fill_diagonal(Wt, 0); Wt /= Wt.sum(1, keepdims=True)
    W = (1 - (K - 1) * wmin) * Wt + wmin; np.fill_diagonal(W, 0)
    F = (1 - sim.ALPHA) * F + sim.ALPHA * np.einsum('ik,kxj->ixj', W, F)
out['iterations'] = len(spreads) - 1; out['delta0'] = round(spreads[0], 4); out['deltaT'] = round(spreads[-1], 5)
out['final_weights'] = W.round(3).tolist()
out['pairwise_mean_dist0'] = [[round(float(np.abs(F0[i] - F0[k]).mean()), 4) for k in range(K)] for i in range(K)]

a = sim.select(Fc); U = sim.utilities(Fc); s = np.sort(U)[::-1]; margin = s[0] - s[1]
out['prop4_radius'] = margin / (4 * sim.LAM.max())
gap_u = lambda r: sim.max_gap(np.clip(Fc - r, 0, 1), np.clip(Fc + r, 0, 1), a)
out['uniform_first_loss'] = bisect(gap_u, 0, 0.5)
out['uniform_gaps'] = {r: round(float(gap_u(r)), 5) for r in (0.005, 0.01, 0.02, 0.05)}

# common-budget box from the three sources
E0 = (F0.max(0) - F0.min(0)).max() / 2
out['common_box_min_budget'] = float(E0)
def gap_E(E):
    L, H = sim.label_box(F0, np.full(K, E))
    if (L > H).any(): return None
    return sim.max_gap(L, H, a)
out['common_gaps'] = {round(E, 3): (None if gap_E(E) is None else round(float(gap_E(E)), 5))
                      for E in (E0 + 1e-9, 0.25, 0.30, 0.40, 0.50)}
# count regime h=2 of 3: smallest delta (given E) with nonempty union, and gap there
cnt = {}
for E in (round(E0 + 0.005, 3), 0.40, 0.50):
    if E < E0: continue
    rows = []
    for dlt in (0.02, 0.05, 0.10, 0.15, 0.20, 0.25):
        g, nb, _ = sim.count_gap(F0, dlt, E, 2, a)
        rows.append((dlt, None if g is None else round(float(g), 5), nb))
    cnt[E] = rows
out['count_regime_h2'] = cnt
# count regime h=2, common budget 0.50: smallest small budget with a nonempty union (bisection)
nonempty = lambda d: sim.count_gap(F0, d, 0.50, 2, a)[0] is not None
lo, hi = 0.0, 0.50
for _ in range(60):
    mid = (lo + hi) / 2
    if nonempty(mid): hi = mid
    else: lo = mid
g_thr, nb_thr, _ = sim.count_gap(F0, hi, 0.50, 2, a)
out['count_h2_E050'] = dict(smallest_nonempty_small_budget=hi, gap_at_threshold=round(float(g_thr), 5), boxes_at_threshold=nb_thr,
    grid={d: (lambda r: [None if r[0] is None else round(float(r[0]), 5), r[1]])(sim.count_gap(F0, d, 0.50, 2, a))
          for d in (0.30, 0.35, 0.40, 0.41, 0.42, 0.43, 0.44, 0.45, 0.50)})
# pairwise source spread per pair (max abs)
out['pair_max_diff'] = [[round(float(np.abs(F0[i] - F0[k]).max()), 4) for k in range(K)] for i in range(K)]
print(json.dumps(out, indent=1, default=float))
np.save(sys.argv[2], Fc) if len(sys.argv) > 2 else None
