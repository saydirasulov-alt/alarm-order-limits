"""G34 (pre-registered 2026-12-23): robustness of the order check to the episode gap, of the scale check to the verdict threshold, and THP graph sizes. No fits.
Usage: python3 G34_ROBUST.py <huawei root> > G34_ROBUST.md"""
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
from scipy.optimize import linprog
_a = sys.argv; U = _a[1]; sys.argv = [_a[0], U, 'X', 'unused.csv', '--no-thp']
exec(open('G28_INJECT.py').read().split("rows = []")[0])
d, D, A, n_dev = load('18V_55N_Wireless', 120.0, False); K = len(D); tau = tau_of(D); Dm = tau.max()
print('# G34: robustness checks (no fits)\n\n## (a) Episode gap\n\n| gap (s) | testable | unshifted PF/CF | 10 s | 30 s | 120 s | median lag on PF edges (s) |\n|---|---|---|---|---|---|---|')
for gap in (300, 600, 1200):
    base = order_check(d, D, gap); test = [e for e, v in base.items() if v != 'not testable']; cells = []
    for B in (0, 10, 30, 120):
        v = order_check(shifted(d, np.round(B * (Dm - tau) / Dm).astype(float)), D, gap, test); cells.append(f"{sum(a == 'parent first' for a in v.values())}/{sum(a == 'child first' for a in v.values())}")
    x = d.sort_values(['start_timestamp', 'alarm_id', 'device_id'], kind='mergesort').reset_index(drop=True); x['ep'] = np.r_[0, np.cumsum(np.diff(x.start_timestamp.values) > gap)]
    F = x.groupby(['ep', 'alarm_id']).start_timestamp.min().unstack().reindex(columns=range(K)).values; L = []
    for (c, e), vv in base.items():
        if vv == 'parent first': b = ~np.isnan(F[:, c]) & ~np.isnan(F[:, e]); L.append(F[b, e] - F[b, c])
    print(f"| {gap} | {len(test)} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {np.median(np.concatenate(L)):.0f} |")
print('\n## (b) Scale check at other verdict thresholds (rho* = largest ratio of reversed to kept edges on a cycle when every other expert edge is kept in the expert order)\n\n| network | p < 0.05: reversed, rho* | p < 0.01 | p < 0.001 |\n|---|---|---|---|')
for k, name in (('24V', '24V_439N_Microwave'), ('25V', '25V_474N_Microwave')):
    Dn = np.load(f'{U}/{name}/{name}/DAG.npy').astype(bool); np.fill_diagonal(Dn, False); Kn = len(Dn); ed = list(zip(*np.where(Dn))); o = pd.read_csv(f'occ_examples/occ_{k}_order.csv'); o = o[o.testable.astype(bool)]; cells = []
    pcol = [c for c in o.columns if c.lower() in ('p', 'p_binom', 'pvalue', 'p_value', 'binom_p')]
    for thr in (0.05, 0.01, 0.001):
        if pcol: sel = o[(o[pcol[0]] < thr) & (o.n_parent_first < o.n_child_first)]
        else: sel = o[[binomtest(int(a), int(a + b), 0.5).pvalue < thr and a < b for a, b in zip(o.n_parent_first, o.n_child_first)]]
        Fs = {(int(p), int(c)) for p, c in zip(sel.parent, sel.child)}; Fe = [x for x in ed if x in Fs]; Ke = [x for x in ed if x not in Fs]; Am = []; bm = []
        for c, e in Fe: r = np.zeros(Kn + 1); r[c] = 1; r[e] = -1; Am.append(r); bm.append(-1)
        for c, e in Ke: r = np.zeros(Kn + 1); r[e] = 1; r[c] = -1; r[Kn] = -1; Am.append(r); bm.append(0)
        cost = np.zeros(Kn + 1); cost[Kn] = 1; res = linprog(cost, A_ub=np.array(Am), b_ub=np.array(bm), bounds=[(None, None)] * Kn + [(0, None)], method='highs'); cells.append(f'{len(Fe)}, {res.x[Kn]:.1f}')
    print(f'| {k} | {cells[0]} | {cells[1]} | {cells[2]} |')
print('\n## (c) Edge counts of converged THP\n'); a = pd.read_csv('G28_A_results.csv'); g = a.groupby(['kind', 'B']).THP_edges.agg(['min', 'max']).reset_index()
print(g.to_markdown(index=False)); g3 = pd.read_csv('G33_results.csv'); print('\nSecond period (G33):', dict(zip(g3.kind + g3.B.astype(str) + '_' + g3.seed.astype(str), g3.THP_edges)))
