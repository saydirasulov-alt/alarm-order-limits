"""G39 (pre-registered 2026-12-25): the largest number of expert edges that a bounded offset shift can reverse.
Usage: python3 G39_BOUNDED_REVERSAL.py <huawei root> <out.csv>"""
import sys, numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
U, OUT = sys.argv[1], sys.argv[2]
NETS = {'18V': '18V_55N_Wireless', '24V': '24V_439N_Microwave', '25V': '25V_474N_Microwave'}
def depth(D):
    K = len(D); tau = np.zeros(K, int)
    for _ in range(K):
        for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
    return tau
def phi(D, q):
    """max number of edges (c,e) with l_e > l_c over level maps l: V -> {0..q}; returns (value, levels)."""
    K = len(D); ed = list(zip(*np.where(D))); m = len(ed)
    if q == 0: return 0, np.zeros(K, int)
    A = np.zeros((m, K + m)); lb = np.full(m, -q)                       # l_e - l_c - (q+1) x >= -q   <=>   x = 1 implies l_e - l_c >= 1
    for i, (c, e) in enumerate(ed): A[i, e] = 1; A[i, c] = -1; A[i, K + i] = -(q + 1)
    r = milp(c=-np.r_[np.zeros(K), np.ones(m)], constraints=LinearConstraint(A, lb, np.inf), integrality=np.ones(K + m),
             bounds=Bounds(np.zeros(K + m), np.r_[np.full(K, q), np.ones(m)]))
    assert r.status == 0, r.message; l = np.round(r.x[:K]).astype(int)
    val = sum(l[e] > l[c] for c, e in ed); assert val == round(-r.fun); return int(val), l
def brute_q1(D):
    K = len(D); ed = list(zip(*np.where(D))); best = 0
    for lo in range(0, 1 << K, 1 << 20):
        x = np.arange(lo, min(lo + (1 << 20), 1 << K), dtype=np.int64); cnt = np.zeros(len(x), np.int16)
        for c, e in ed: cnt += (((x >> e) & 1) > ((x >> c) & 1))
        best = max(best, int(cnt.max()))
    return best
def forward_check(D, l, q, rng, n=20000, M=1.0):
    K = len(D); tau = depth(D); Dm = tau.max(); ed = list(zip(*np.where(D))); h = M * l; worst_neg = 0.0; worst_max = 0.0; same = True
    for _ in range(n):
        a = rng.uniform(0, 1); s = a * (M / Dm) * tau + 0.0; o = rng.uniform(-1, 1, K)   # 0 <= s_e - s_c <= M on every edge
        S = rng.uniform(size=K) < 0.5; s2 = s - h; o2 = o + h; same &= bool(np.allclose((s + o)[S], (s2 + o2)[S]))
        for c, e in ed:
            if S[c] and S[e]:
                d = (s2[c] - s2[e]) if l[e] > l[c] else (s2[e] - s2[c]); worst_neg = min(worst_neg, d); worst_max = max(worst_max, d)
    return same, worst_neg, worst_max
rows = []; rng = np.random.default_rng(39)
for net, name in NETS.items():
    D = np.load(f'{U}/{name}/{name}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); m = int(D.sum()); tau = depth(D); Dm = int(tau.max())
    L = max(tau[e] - tau[c] for c, e in zip(*np.where(D))); prev = -1
    for q in range(0, Dm + 2):
        v, l = phi(D, q); assert v >= prev; prev = v
        row = dict(network=net, K=K, edges=m, longest_path=Dm, L=int(L), q=q, phi=v, share=v / m)
        if q == 0: assert v == 0
        if q >= Dm: assert v == m
        if q < Dm: assert v < m
        if q == 1: b = brute_q1(D); assert b == v, (b, v); row['brute_force'] = b
        if q in (1, 2):
            same, neg, mx = forward_check(D, l, q, rng); assert same and neg >= -1e-12 and mx <= (q + 1) + 1e-12; row.update(times_unchanged=same, min_delay=neg, max_delay_over_M=mx)
        rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
