"""Supplementary experiments for Section 6.12.

Usage (from the repository root):
  python section_6_12/sim.py rows.json rows_bias.json
rows.json: budget slack and sampling (Table 12); rows_bias.json: shared-bias test (Table 13).

Re-implements the decision pipeline (Eqs. (1)-(5), Pareto filter, Chebyshev
utility (11)) and the exact interval verifier (Eqs. (17), (22)-(24)) and runs:
  A. budget slack: errors fill only a fraction rho of valid budgets;
  B. undetected underestimation: supplied budgets below the realised errors;
  C. Monte Carlo sampling of the reference box versus the exact worst case.
"""
import itertools, json, sys
import numpy as np

LAM = np.array([0.40, 0.35, 0.25])
N_ALT, N_CRIT = 33, 3
ALPHA, ETA, EPS, CAP = 0.3, 50.0, 0.01, 100
TOL = 1e-11
WIDEN = 1e-12  # endpoint widening for floating-point comparisons


# ------------------------------------------------------------------ decision rule
def utilities(A):
    ideal = A.max(axis=0)
    return 1.0 - (LAM * (ideal - A)).max(axis=1)


def select(A):
    n = A.shape[0]
    nd = np.ones(n, bool)
    for x in range(n):
        ge = (A >= A[x]).all(axis=1) & (A > A[x]).any(axis=1)
        if ge.any():
            nd[x] = False
    U = utilities(A)
    ws = A @ LAM
    cand = [x for x in range(n) if nd[x]]
    return max(cand, key=lambda x: (round(U[x], 12), round(ws[x], 12), -x))


def consensus(F0):
    K = F0.shape[0]
    wmin = min(0.05, 1.0 / (2 * (K - 1)))
    W = np.full((K, K), 1.0 / (K - 1)); np.fill_diagonal(W, 0)
    F = F0.copy()
    for t in range(CAP):
        spread = max(np.abs(F[i] - F[k]).max() for i in range(K) for k in range(K))
        if spread < EPS:
            break
        D = np.array([[np.abs(F[i] - F[k]).mean() for k in range(K)] for i in range(K)])
        Wt = W * np.exp(-ETA * D); np.fill_diagonal(Wt, 0)
        Wt /= Wt.sum(axis=1, keepdims=True)
        W = (1 - (K - 1) * wmin) * Wt + wmin; np.fill_diagonal(W, 0)
        F = (1 - ALPHA) * F + ALPHA * np.einsum('ik,kxj->ixj', W, F)
    return F.mean(axis=0)


# ------------------------------------------------------------------ exact verifier
def max_gap(L, H, a, lam=None):
    lam = LAM if lam is None else lam
    """Exact max over the box [L,H] of max_x U_Z(x) - U_Z(a), Eq. (22)."""
    n, m = L.shape
    ell = L.max(axis=0)
    Hm = H.copy(); Hm[a] = -np.inf
    hhat = np.maximum(L[a], Hm.max(axis=0))
    v = lam * (hhat - L[a])
    lx = np.maximum(ell[None, :], H)
    u = lam * (lx - H)
    c = lam * (H - L[a])
    if m == 1:
        R = c[:, 0].copy(); R[a] = -np.inf
        return R.max()
    # max over k != j of u: use top-2
    order = np.argsort(-u, axis=1)
    top1 = u[np.arange(n), order[:, 0]]; top2 = u[np.arange(n), order[:, 1]]
    excl = np.where(np.arange(m)[None, :] == order[:, [0]], top2[:, None], top1[:, None])
    R = np.minimum(c, v[None, :] - excl).max(axis=1)
    R[a] = -np.inf
    return R.max()


def label_box(F0, r):
    L = np.maximum(0, (F0 - r[:, None, None]).max(axis=0) - WIDEN)
    H = np.minimum(1, (F0 + r[:, None, None]).min(axis=0) + WIDEN)
    return L, H


def count_gap(F0, delta, E, h, a):
    """Exact Eq. (24): max gap over the union of h-subset intersection boxes.
    Returns (gap, number of nonempty boxes, union-contains-function)."""
    K = F0.shape[0]
    QL = np.maximum(0, (F0 - E).max(axis=0) - WIDEN); QH = np.minimum(1, (F0 + E).min(axis=0) + WIDEN)
    if (QL > QH).any():
        return None, 0, []
    QiL = np.maximum(QL, F0 - delta - WIDEN); QiH = np.minimum(QH, F0 + delta + WIDEN)
    ok = [(QiL[i] <= QiH[i]).all() for i in range(K)]
    best, boxes = -np.inf, []
    for S in itertools.combinations([i for i in range(K) if ok[i]], h):
        L = QiL[list(S)].max(axis=0); H = QiH[list(S)].min(axis=0)
        if (L > H).any():
            continue
        boxes.append((L, H))
        best = max(best, max_gap(L, H, a))
    if not boxes:
        return None, 0, []
    return best, len(boxes), boxes


def in_union(Z, boxes):
    return any(((Z >= L - 1e-12) & (Z <= H + 1e-12)).all() for L, H in boxes)


# ------------------------------------------------------------------ generator
def profile(rng, K, b, structure, rho):
    Z = rng.uniform(0.2, 0.8, (N_ALT, N_CRIT))
    delta = rng.uniform(0.005, 0.04); E = rng.uniform(0.08, 0.20)
    F0 = np.empty((K, N_ALT, N_CRIT))
    for i in range(K - b):
        F0[i] = Z + rng.uniform(-rho * delta, rho * delta, Z.shape)
    sign = rng.choice([-1.0, 1.0], Z.shape)
    for i in range(K - b, K):
        if structure == 'indep':
            e = rng.uniform(-rho * E, rho * E, Z.shape)
        elif structure == 'coherent':
            e = rho * E * sign
        else:
            mask = rng.random(Z.shape) < 0.10
            e = mask * rho * E * rng.choice([-1.0, 1.0], Z.shape)
        F0[i] = Z + e
    return Z, np.clip(F0, 0, 1), delta, E


def ref_choice(Z):
    U = utilities(Z)
    s = np.sort(U)
    return int(np.argmax(U)), s[-1] - s[-2]


# ------------------------------------------------------------------ experiments
def run(seed=20261216, per_cell=60, mc_samples=2000):
    rng = np.random.default_rng(seed)
    rows = []
    cells = [(K, b, s) for K in (6, 12) for b in (1, K // 3, 2 * K // 3)
             for s in ('indep', 'coherent', 'sparse')]
    for rho in (1.0, 0.75, 0.5):
        for K, b, s in cells:
            for _ in range(per_cell):
                Z, F0, delta, E = profile(rng, K, b, s, rho)
                xz, margin = ref_choice(Z)
                a = select(consensus(F0))
                h = K - b
                rec = dict(rho=rho, K=K, b=b, s=s, hit=int(a == xz), margin=margin)
                # A: valid budgets, three information regimes
                Lc, Hc = label_box(F0, np.full(K, E))
                rec['common'] = int((Lc <= Hc).all() and max_gap(Lc, Hc, a) < -TOL)
                r = np.array([delta] * h + [E] * b)
                Ll, Hl = label_box(F0, r)
                gl = max_gap(Ll, Hl, a)
                rec['labels'] = int(gl < -TOL)
                g, nb, boxes = count_gap(F0, delta, E, h, a)
                rec['count'] = int(g is not None and g < -TOL)
                # B: supplied budgets scaled by f (f*rho < 1 means underestimation)
                for f in (0.75, 0.4):
                    g2, nb2, boxes2 = count_gap(F0, f * delta, f * E, h, a)
                    rec[f'nonempty_{f}'] = int(nb2 > 0)
                    rec[f'contains_{f}'] = int(nb2 > 0 and in_union(Z, boxes2))
                    cert = int(g2 is not None and g2 < -TOL)
                    rec[f'cert_{f}'] = cert
                    rec[f'wrong_{f}'] = int(cert and a != xz)
                # C: Monte Carlo sampling of the label-known box
                S = rng.uniform(Ll, np.maximum(Ll, Hl), (mc_samples,) + Ll.shape)
                ideal = S.max(axis=1)
                Us = 1 - (LAM * (ideal[:, None, :] - S)).max(axis=2)
                Ua = Us[:, a].copy(); Us[:, a] = -np.inf
                rec['mc_pass'] = int((Us.max(axis=1) < Ua - TOL).all())
                rec['exact_gap_labels'] = float(gl)
                rows.append(rec)
        print('rho done', rho, file=sys.stderr)
    return rows


def self_test():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(300):
        n, m = int(rng.integers(2, 4)), int(rng.integers(1, 3))
        lam = rng.dirichlet(np.ones(m))
        L = rng.uniform(0, 1, (n, m)); H = L + rng.uniform(0, 1, (n, m)) * (1 - L)
        a = int(rng.integers(n))
        best = -np.inf
        for bits in itertools.product([0, 1], repeat=n * m):
            Zc = np.where(np.array(bits).reshape(n, m) == 1, H, L)
            U = 1 - (lam * (Zc.max(0) - Zc)).max(1)
            best = max(best, max(U[x] - U[a] for x in range(n) if x != a))
        worst = max(worst, abs(max_gap(L, H, a, lam) - best))
    Z3 = np.array([[0.289, 0.806, 0.753], [0.378, 0.612, 0.279], [0.104, 0.388, 0.261]])
    rad = 0.06376923
    g71 = max_gap(np.clip(Z3 - rad, 0, 1), np.clip(Z3 + rad, 0, 1), 0)
    return worst, g71


if __name__ == '__main__':
    w, g71 = self_test()
    print('corner check max abs diff', w, '; Sec 7.1 gap at radius', g71)
    rows = run()
    json.dump(rows, open(sys.argv[1], 'w'))
    print('records', len(rows))


def run_bias(seed=20261217, per_cell=60, beta=0.8, noise=0.2, f_small=0.5, rho_err=0.75):
    """B: reliable sources share a common systematic bias (beta*delta) plus small
    independent noise; the supplied small budget is underestimated (f_small*delta)."""
    rng = np.random.default_rng(seed)
    rows = []
    for K in (6, 12):
        for b in (1, K // 3, 2 * K // 3):
            for s in ('indep', 'coherent', 'sparse'):
                for _ in range(per_cell):
                    Z = rng.uniform(0.2, 0.8, (N_ALT, N_CRIT))
                    delta = rng.uniform(0.005, 0.04); E = rng.uniform(0.08, 0.20)
                    common = beta * delta * rng.choice([-1.0, 1.0], Z.shape)
                    F0 = np.empty((K, N_ALT, N_CRIT))
                    for i in range(K - b):
                        F0[i] = Z + common + rng.uniform(-noise * delta, noise * delta, Z.shape)
                    sign = rng.choice([-1.0, 1.0], Z.shape)
                    for i in range(K - b, K):
                        Er = rho_err * E
                        if s == 'indep':
                            e = rng.uniform(-Er, Er, Z.shape)
                        elif s == 'coherent':
                            e = Er * sign
                        else:
                            e = (rng.random(Z.shape) < 0.10) * Er * rng.choice([-1.0, 1.0], Z.shape)
                        F0[i] = Z + e
                    F0 = np.clip(F0, 0, 1)
                    xz, _ = ref_choice(Z)
                    a = select(consensus(F0))
                    h = K - b
                    rec = dict(K=K, b=b, s=s, hit=int(a == xz))
                    for tag, dl in (('valid', delta), ('under', f_small * delta)):
                        g, nb, boxes = count_gap(F0, dl, E, h, a)
                        cert = int(g is not None and g < -TOL)
                        rec[f'{tag}_nonempty'] = int(nb > 0)
                        rec[f'{tag}_contains'] = int(nb > 0 and in_union(Z, boxes))
                        rec[f'{tag}_cert'] = cert
                        rec[f'{tag}_wrong'] = int(cert and a != xz)
                    rows.append(rec)
    return rows


if __name__ == '__main__' and len(sys.argv) > 2:
    rb = run_bias()
    json.dump(rb, open(sys.argv[2], 'w'))
    print('bias records', len(rb))
