"""Numerical checks added in the revision (deterministic, seconds). Output: THEORY_CHECKS_V4.md
1. Example of Proposition 4 by enumeration, and the bound of Proposition 4 on random edge sets.
2. Scope of the offset model (remark after Definition 2): the reversal of Theorem 1 reproduces every logged timestamp when the offset has
   (i) a random component independent of the incident and (ii) a component that varies with calendar time, using o'_v(x) = o_v(x + h_v) + h_v.
3. Constraints on the alarm set S: the construction leaves the set of types of every incident unchanged."""
import numpy as np, itertools
rng = np.random.default_rng(4); out = ["# Numerical checks added in the revision", ""]
# 1a enumeration: r = 100 reference edges, 70 shared with the generating graph (|G_g| = 100), estimate with k = 100 edges and 50 in the reference
r, sh, k, inR = 100, 70, 100, 50; vals = []
for a in range(0, sh + 1):                      # a: estimate edges in R and G_g
    b = inR - a                                 # b: in R only
    if not 0 <= b <= r - sh: continue
    for c in range(0, r - sh + 1):              # c: in G_g only
        if a + b + c <= k: vals.append(2 * (a + c) / (k + r))
out += [f"1a. Example of Proposition 4 (r=100, rho=0.7, k=100, F1 vs reference 0.5): F1 vs generating graph ranges over [{min(vals):.2f}, {max(vals):.2f}]; bound 1-rho = 0.30 gives [0.20, 0.80]: {'PASS' if abs(min(vals)-0.2)<1e-12 and abs(max(vals)-0.8)<1e-12 else 'FAIL'}"]
# 1b random check of |F1(R) - F1(Gg)| <= 2 min{k, r(1-rho)}/(k+r)
bad = 0; n1 = 20000; tight = 0.0
for _ in range(n1):
    U = int(rng.integers(40, 400)); r_ = int(rng.integers(5, U // 2)); R = set(rng.choice(U, r_, replace=False).tolist()); keep = int(rng.integers(0, r_ + 1))
    Rl = list(R); rng.shuffle(Rl); G = set(Rl[:keep]); rest = [x for x in range(U) if x not in R]; rng.shuffle(rest); G |= set(rest[:r_ - keep])
    k_ = int(rng.integers(1, U)); E = set(rng.choice(U, k_, replace=False).tolist()); rho = len(R & G) / r_
    d = abs(2 * len(E & R) / (k_ + r_) - 2 * len(E & G) / (k_ + r_)); b = 2 * min(k_, r_ * (1 - rho)) / (k_ + r_); bad += d > b + 1e-12; tight = max(tight, d - b)
out += [f"1b. Proposition 4 bound on {n1} random (reference, generating graph, estimate) triples: violations {bad}, largest (difference - bound) {tight:.2e}: {'PASS' if bad == 0 else 'FAIL'}", ""]
# 2 and 3: sample-path identity of the reversed model with random and time-varying offsets, random alarm sets
K = 6; edges = [(0, 1), (1, 2), (0, 2), (2, 3), (1, 4), (4, 5)]; tau = np.zeros(K, int)
for _ in range(K):
    for c, e in edges: tau[e] = max(tau[e], tau[c] + 1)
M = 50.0; h = M * tau; n = 50000; amp = rng.uniform(0, 20, K); per = rng.uniform(600, 86400, K); base = rng.uniform(-30, 30, K)
o = lambda v, x: base[v] + amp[v] * np.sin(2 * np.pi * x / per[v])          # calendar-time-varying offset, independent of the incident
o_rev = lambda v, x: o(v, x + h[v]) + h[v]
s = np.full((n, K), np.nan); s[:, 0] = rng.uniform(0, 1e6, n); present = rng.random((n, K)) < 0.7; present[:, 0] = True
Lg = max(tau[e] - tau[c] for c, e in edges)                                 # increments are bounded by M / L so that the delay on EVERY edge, shortcuts included, stays in (0, M]
for v in range(1, K):                                                        # onset = latest present parent + increment in (0, M/L]; absent if no present parent
    par = [c for c, e in edges if e == v]; pm = np.where(present[:, par], s[:, par], -np.inf).max(1); ok = np.isfinite(pm) & present[:, v]
    s[:, v] = np.where(ok, pm + rng.uniform(0.01, M / Lg, n), np.nan); present[:, v] = ok
fd = np.column_stack([s[:, e] - s[:, c] for c, e in edges]); fmin, fmax = float(np.nanmin(fd)), float(np.nanmax(fd)); assert fmin > 0 and fmax <= M, (fmin, fmax)
eps = rng.normal(0, 3, (n, K)) + rng.uniform(0, 15, (n, K))                  # noise including a random offset component (e.g. polling phase)
t = np.column_stack([s[:, v] + o(v, s[:, v]) + eps[:, v] for v in range(K)])
s2 = s - h; t2 = np.column_stack([s2[:, v] + o_rev(v, s2[:, v]) + eps[:, v] for v in range(K)])
same = np.nanmax(np.abs(t - t2)); prec = min(np.nanmin(s2[:, c] - s2[:, e]) for c, e in edges); dmax = max(np.nanmax(s2[:, c] - s2[:, e]) for c, e in edges)
setsame = bool((np.isnan(t) == np.isnan(t2)).all()); L = max(tau[e] - tau[c] for c, e in edges)
out += [f"2a. Forward model: delays on all {len(edges)} edges lie in [{fmin:.3f}, {fmax:.3f}], within (0, M]: PASS"]
out += [f"2. Reversed model with random and calendar-time-varying offsets ({n} incidents, K={K}, M={M:g}): largest |t - t'| = {same:.2e}; smallest reversed delay s'_c - s'_e = {prec:.3f} (>= 0 required); largest reversed delay {dmax:.1f} <= M L = {M*L:.0f}: {'PASS' if same < 1e-6 and prec >= 0 and dmax <= M*L + 1e-9 else 'FAIL'}",
        f"3. Alarm sets: every incident has the same set of types in both models: {'PASS' if setsame else 'FAIL'} ({int(present.sum())} alarms, {len(set(map(tuple, present)))} distinct sets)"]
open('THEORY_CHECKS_V4.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
