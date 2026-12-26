"""TCCM: Topology-Constrained Conditional-Moment inference of a type-level causal DAG from windowed alarm counts (pre-registered as G24).
Model: N_iu | parents ~ Poisson(mu_i H + sum_j alpha_ij Z_ju), Z_ju = neighbourhood-aggregated count of type j around device u. No kernel and no event order is used."""
import numpy as np

def window_counts(t, a, u, n, K, A, T, H=600.0):
    """X[w, u, i] counts and Z[w, u, j] neighbourhood aggregates (device itself included), flattened to (N, K)."""
    W = int(T // H); keep = (t >= 0) & (t < W * H); w = (t[keep] // H).astype(int); X = np.zeros((W, n, K), np.float32); np.add.at(X, (w, u[keep], a[keep]), 1.0)
    Z = X if A is None else np.einsum('uv,wvk->wuk', (A | np.eye(n, dtype=bool)).astype(np.float32), X)
    return X.reshape(-1, K).astype(float), Z.reshape(-1, K).astype(float)

class _Target:
    """Poisson identity-link fits for one target type, using only the rows where the target count is positive plus column sums."""
    def __init__(self, x, Z):
        self.N = len(x); nz = x > 0; self.x = x[nz]; self.Znz = Z[nz]; self.S = Z.sum(0); self.sx = x.sum(); self.cache = {}
    def fit(self, P, iters=200):
        key = tuple(sorted(P))
        if key in self.cache: return self.cache[key]
        if self.sx == 0: self.cache[key] = (0.0, 0.0, np.zeros(len(key))); return self.cache[key]
        Zp = self.Znz[:, key]; Sp = self.S[list(key)]; a = self.sx / self.N * 0.5; b = np.full(len(key), 0.5 * self.sx / max(Sp.sum(), 1e-9)) if key else np.zeros(0)
        for _ in range(iters):                                                   # EM for a sum of Poisson sources (monotone in the likelihood)
            lam = a + Zp @ b; r = self.x / lam; a_new = a * r.sum() / self.N; b_new = b * (Zp.T @ r) / np.maximum(Sp, 1e-12) if key else b
            if abs(a_new - a) <= 1e-9 * a and (not key or np.max(np.abs(b_new - b)) <= 1e-9 * max(b.max(), 1e-12)): a, b = a_new, b_new; break
            a, b = max(a_new, 1e-300), b_new
        lam = a + Zp @ b; ll = float(self.x @ np.log(lam) - self.N * a - Sp @ b); self.cache[key] = (ll, a, b); return self.cache[key]

def tccm(X, Z, max_edges=None, verbose=False):
    """Greedy BIC search. Returns G[parent, child] (bool), coefficient matrix alpha[child, parent], and the order in which edges were added."""
    N, K = X.shape; T = [_Target(X[:, i], Z) for i in range(K)]; pen = 0.5 * np.log(N); par = [[] for _ in range(K)]; G = np.zeros((K, K), bool); reach = np.eye(K, dtype=bool)   # reach[a, b]: a is an ancestor of (or equal to) b
    base = np.array([T[i].fit([])[0] for i in range(K)]); gain = np.full((K, K), -np.inf)                                                                              # gain[j, i] of adding j -> i
    def refresh(i):
        for j in range(K):
            gain[j, i] = -np.inf if (j == i or G[j, i] or T[i].sx == 0 or T[j].sx == 0) else T[i].fit(par[i] + [j])[0] - base[i] - pen
    for i in range(K): refresh(i)
    added = []
    while max_edges is None or len(added) < max_edges:
        g = np.where(reach.T, -np.inf, gain)                                     # j -> i is forbidden when i is already an ancestor of j
        j, i = np.unravel_index(np.argmax(g), g.shape)
        if not np.isfinite(g[j, i]) or g[j, i] <= 0: break
        G[j, i] = True; par[i].append(int(j)); base[i] = T[i].fit(par[i])[0]; added.append((int(j), int(i), float(g[j, i])))
        reach |= np.outer(reach[:, j], reach[i, :]); refresh(i)
        if verbose and len(added) % 20 == 0: print(len(added), 'edges', flush=True)
    alpha = np.zeros((K, K))
    for i in range(K):
        if par[i]: alpha[i, sorted(par[i])] = T[i].fit(par[i])[2]
    return G, alpha, added

def f1(G, D): return 2 * int((G & D).sum()) / max(int(G.sum()) + int(D.sum()), 1)

def simulate(A, mu, alpha, T, off, rng, delay=40.0):
    """Topological Hawkes simulator of G21 (branching construction). alpha[i, j]: children of type i per neighbouring device per event of type j."""
    n, K = len(A), len(mu); Abar = A | np.eye(n, dtype=bool); nbr = [np.where(Abar[v])[0] for v in range(n)]; ptr = np.concatenate([[0], np.cumsum([len(x) for x in nbr])]); flat = np.concatenate(nbr)
    cnt = rng.poisson(mu[None, :] * T, (n, K)); v, j = np.nonzero(cnt); v = np.repeat(v, cnt[v, j]); j = np.repeat(j, cnt[cnt > 0]); t = rng.uniform(0, T, len(v)); ts, js, vs = [], [], []
    while len(t):
        ok = t <= T; t, j, v = t[ok], j[ok], v[ok]; ts.append(t); js.append(j); vs.append(v); nt, nj, nv = [], [], []
        for s0 in range(0, len(t), 100000):
            tt, jj, vv = t[s0:s0 + 100000], j[s0:s0 + 100000], v[s0:s0 + 100000]; deg = ptr[vv + 1] - ptr[vv]; src = np.repeat(np.arange(len(tt)), deg)
            w = flat[np.concatenate([np.arange(ptr[x], ptr[x + 1]) for x in vv])] if len(vv) else np.zeros(0, int)
            c = rng.poisson(alpha[:, jj[src]].T); pi, ki = np.nonzero(c); rep = c[pi, ki]; pi = np.repeat(pi, rep); ki = np.repeat(ki, rep)
            nt.append(tt[src[pi]] + rng.exponential(delay, len(pi))); nj.append(ki); nv.append(w[pi])
        t, j, v = (np.concatenate(nt), np.concatenate(nj), np.concatenate(nv)) if nt else (np.zeros(0), np.zeros(0, int), np.zeros(0, int))
    t, j, v = np.concatenate(ts), np.concatenate(js), np.concatenate(vs); return t + off[j], j, v
