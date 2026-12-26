"""G27 (pre-registered 2026-12-23 in A2_PROTOCOL.md): measured reporting grid per alarm type.
Test A: chi2 of start_timestamp mod P, null = episodes shifted as wholes by U{0..P-1}. Test B: direction prediction on reference edges.
Usage: python3 G27_GRID.py <huawei root> <occ_examples dir> [--out G27_results]"""
import sys, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import fisher_exact
U, O = sys.argv[1], sys.argv[2]; OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'G27_results'
NETS = {'18V': ('18V_55N_Wireless', 600), '24V': ('24V_439N_Microwave', 60), '25V': ('25V_474N_Microwave', 60)}
PS = [10, 15, 30, 60, 300, 900]; NMIN = 500; NULL = 9999; rng = np.random.default_rng(27)
def episodes(d, top, gap):
    d = d.sort_values(['start_timestamp', 'alarm_id', 'device_id'], kind='mergesort').reset_index(drop=True)
    grp = connected_components(csr_matrix(top), directed=False)[1][d.device_id.values] if top is not None else np.zeros(len(d), int); ep = np.zeros(len(d), int); e0 = 0
    for g in np.unique(grp):
        idx = np.where(grp == g)[0]; lab = np.r_[0, np.cumsum(np.diff(d.start_timestamp.values[idx]) > gap)]; ep[idx] = lab + e0; e0 += lab.max() + 1
    d['ep'] = ep; return d
def chi(r, P): h = np.bincount(r, minlength=P); e = len(r) / P; return ((h - e) ** 2 / e).sum()
rows = []; edge_rows = []
for k, (name, gap) in NETS.items():
    d = pd.read_csv(f'{U}/{name}/{name}/Alarm.csv'); import os; tp = f'{U}/{name}/{name}/Topology.npy'; top = (np.load(tp) > 0) if os.path.exists(tp) else None; d = episodes(d, top, gap)
    ne = d.ep.max() + 1; types = [a for a, c in d.alarm_id.value_counts().items() if c >= NMIN]
    ntest = len(types) * len(PS); thr = 0.05 / ntest; grid = {}
    for a in sorted(types):
        g = d[d.alarm_id == a]; t = g.start_timestamp.values.astype(np.int64); e = g.ep.values
        for P in PS:
            obs = chi(t % P, P); null = np.array([chi((t + rng.integers(0, P, ne)[e]) % P, P) for _ in range(NULL)])
            p = (1 + (null >= obs).sum()) / (NULL + 1)
            rows.append(dict(net=k, alarm=a, n=len(g), P=P, chi2_df=obs / (P - 1), null_mean_df=null.mean() / (P - 1), p=p, grid=p <= thr))
            if p <= thr: grid.setdefault(a, []).append(P)
        print(k, a, len(g), grid.get(a), flush=True)
    o = pd.read_csv(f'{O}/occ_{k}_order.csv'); o = o[o.testable.astype(bool)]
    for _, r in o.iterrows():
        gp, gc = r.parent in grid, r.child in grid
        if gp != gc: edge_rows.append(dict(net=k, parent=r.parent, child=r.child, gridded='parent' if gp else 'child', child_first=str(r.verdict).startswith('child first')))
R = pd.DataFrame(rows); R.to_csv(OUT + '_typetest.csv', index=False); E = pd.DataFrame(edge_rows); E.to_csv(OUT + '_edges.csv', index=False)
print('gridded types per net:', R[R.grid].groupby('net').alarm.nunique().to_dict()); print('edges with exactly one gridded endpoint:', len(E), E.groupby('net').size().to_dict())
if len(E) >= 3:
    a = int(((E.gridded == 'parent') & E.child_first).sum()); b = int(((E.gridded == 'parent') & ~E.child_first).sum())
    c = int(((E.gridded == 'child') & E.child_first).sum()); dd = int(((E.gridded == 'child') & ~E.child_first).sum())
    print('table [parent gridded: child-first, other | child gridded: child-first, other]', a, b, c, dd, 'Fisher one-sided p =', fisher_exact([[a, b], [c, dd]], alternative='greater')[1])
else: print('Test B not run: fewer than 3 edges')
