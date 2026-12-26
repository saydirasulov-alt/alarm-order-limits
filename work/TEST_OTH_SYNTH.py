"""G5 implementation gate (pre-registered): OTH on synthetic topological Hawkes with order-reversing per-type offsets."""
import numpy as np, sys
from OTH import simulate, fit, neighbourhoods
COMP = sys.argv[1] if len(sys.argv) > 1 else 'default'
rng = np.random.default_rng(3)
n, K, T = 200, 6, 3 * 86400.0
A = np.zeros((n, n), bool)
for v in range(1, n): w = rng.integers(0, v); A[v, w] = A[w, v] = True          # random tree, mean degree ~2
alpha = np.zeros((K, K)); true = [(0, 1), (1, 2), (0, 3), (3, 4), (2, 5)]
for c, e in true: alpha[e, c] = 0.15
mu = np.full(K, 2e-5); off = np.array([30.0, -30.0, 0.0, 0.0, 0.0, 0.0]); off -= off.mean()
t, a, u = simulate(A, mu, alpha, 1 / 60, T, off, rng)
t = t - t.min(); print('events', len(t))
# observed order on true edge 0->1 (same device): share of cause first
def share(c, e):
    s = []
    for v in range(n):
        tc = np.sort(t[(a == c) & (u == v)]); te = np.sort(t[(a == e) & (u == v)])
        for x in tc:
            i = np.searchsorted(te, x); cand = [te[j] - x for j in (i - 1, i) if 0 <= j < len(te)]
            if cand:
                l = min(cand, key=abs)
                if abs(l) <= 300 and l != 0: s.append(l > 0)
    return np.mean(s)
print('observed cause-first share 0->1:', round(share(0, 1), 3), ' 1->2:', round(share(1, 2), 3))
N = neighbourhoods(A, True); ok = True
for offs in (True, False):
    al, o, f, npairs = fit(t, a, u, N, n, K, T, offsets=offs, comp=COMP)
    off_d = al.T.copy(); np.fill_diagonal(off_d, -np.inf)                      # off_d[c, e] = alpha[e, c]
    flat = [(off_d[c, e], c, e) for c in range(K) for e in range(K) if c != e]
    top = {(c, e) for _, c, e in sorted(flat, reverse=True)[:len(true)]}
    dirn = np.mean([off_d[c, e] > off_d[e, c] for c, e in true])
    print(f"offsets={offs}: pairs {npairs}, top-5 = {sorted(top)}, direction acc {dirn:.2f}, offsets est {np.round(o, 1)} (true {np.round(off, 1)})")
    if offs: ok = (top == set(true)) and dirn == 1.0
print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
