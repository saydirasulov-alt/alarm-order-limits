"""Numerical checks for THEORY_v0.tex.
1. Theorem 1 construction: for a DAG G, bounded delays (<= M) and offsets o, the reversed model (G^T, s' = s - M*tau, o' = o + M*tau)
   reproduces the observed timestamps exactly and satisfies the precedence constraints of G^T.
2. Proposition 2 threshold: two types, offsets bounded by B; a reversed explanation with admissible offsets exists for some admissible
   truth iff sup Delta <= 4B. Checked on a grid.
3. Illustrative ratio (not a test): per network, median |lag| of expert edges (E1_edge_order_*.csv) divided by 4B, B = half the OTH offset range (G5).
Output: THEORY_CHECKS.md"""
import numpy as np, pandas as pd, glob
rng = np.random.default_rng(0); out = ["# Numerical checks for THEORY_v0", ""]
# 1
K = 5; edges = [(0, 1), (1, 2), (0, 2), (2, 3), (1, 4)]; tau = np.array([0, 1, 2, 3, 2]); M = 100.0     # tau: a topological order index
n = 20000; s = np.zeros((n, K)); s[:, 0] = rng.uniform(0, 1e4, n)
for v in range(1, K):
    pars = [c for c, e in edges if e == v]
    s[:, v] = np.max([s[:, c] for c in pars], axis=0) + rng.uniform(0, M / 2, n)    # each edge delay s_e - s_c in [0, M]
assert all(((s[:, e] - s[:, c]) >= 0).all() and ((s[:, e] - s[:, c]) <= M).all() for c, e in edges)
o = rng.uniform(-20, 20, K); eps = rng.normal(0, 3, (n, K)); t = s + o + eps
s2 = s - M * tau; o2 = o + M * tau; t2 = s2 + o2 + eps
prec_rev = all(((s2[:, c] - s2[:, e]) >= -1e-9).all() for c, e in edges)                   # reversed edge e -> c needs s'_c >= s'_e
out += [f"1. Theorem 1 construction: observed timestamps identical: {np.allclose(t, t2)}; precedence of every reversed edge holds: {prec_rev}", ""]
assert np.allclose(t, t2) and prec_rev
# 2
ok = True; rows = []
for B in (10.0, 20.0, 40.0):
    for D in np.linspace(5, 200, 40):
        # worst admissible truth for identifiability: o_c = +B, o_e = -B (effect reported earliest)
        need = (-2 * B) + D                       # o'_e - o'_c required for a reversed explanation with M = sup Delta = D
        exists = need <= 2 * B                    # admissible iff the required difference fits in [-2B, 2B]
        ok &= (exists == (D <= 4 * B))
    rows.append(B)
out += [f"2. Proposition 2 threshold (reversal admissible iff sup Delta <= 4B) holds on grid B in {rows}, sup Delta in [5, 200] s: {ok}", ""]
assert ok
# 3
rec = []
for net in ('18V_55N_Wireless', '24V_439N_Microwave', '25V_474N_Microwave'):
    O = pd.read_csv(f'E1_edge_order_{net}.csv'); off = np.load(f'G5_offsets_{net}_off.npy'); B = (off.max() - off.min()) / 2
    rec.append(dict(network=net, median_abs_lag_s=O.median_abs_delay_s.median(), q75_abs_lag_s=O.median_abs_delay_s.quantile(0.75),
                    OTH_offset_half_range_B_s=B, four_B_s=4 * B, illustrative_lag_to_offset_ratio=O.median_abs_delay_s.median() / (4 * B)))
out += ["3. Illustrative lag-to-offset ratio: median |lag| of expert edges divided by 4B, with B the half-range of the fitted G5 OTH offsets.",
        "   Not an identifiability test: medians replace essential suprema, B is model-based, and Proposition 1 assumes paired incidents and known noise.", "",
        pd.DataFrame(rec).round(1).to_markdown(index=False)]
open('THEORY_CHECKS.md', 'w').write('\n'.join(out)); print('\n'.join(out))
