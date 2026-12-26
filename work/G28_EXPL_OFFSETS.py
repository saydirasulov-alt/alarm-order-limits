"""Exploratory follow-up to G28 Part A (written after its results): per-type recovery of injected offsets against type frequency, 18V. Usage: python3 G28_EXPL_OFFSETS.py <huawei root> <out.csv>"""
import sys, numpy as np, pandas as pd
from OTH import fit, neighbourhoods
sys.argv = [sys.argv[0], sys.argv[1], 'X', sys.argv[2]]
import importlib.util as iu
src = open('G28_INJECT.py').read().split("rows = []")[0]; exec(src)
d, D, A, n_dev = load('18V_55N_Wireless', 120.0, False); K = len(D); N = neighbourhoods(A, False); tau = tau_of(D); cnt = np.bincount(d.alarm_id.values, minlength=K)
deg = D.sum(0) + D.sum(1)
def off(o):
    x = shifted(d, o); T = float(x.start_timestamp.max()) + 1.0
    return np.asarray(fit(x.start_timestamp.values.astype(float), x.alarm_id.values, x.device_id.values, N, n_dev, K, T, offsets=True)[1])
o0 = off(np.zeros(K)); rows = []
for B in (30, 120):
    for s in range(400, 405):
        o = np.random.default_rng(s).integers(-B, B + 1, K).astype(float); oh = off(o) - o0
        for v in range(K): rows.append(dict(B=B, seed=s, type=v, n=int(cnt[v]), degree=int(deg[v]), injected=o[v], recovered=oh[v]))
R = pd.DataFrame(rows); R.to_csv(sys.argv[3], index=False)
for B, g in R.groupby('B'):
    for lab, m in (('all types', g.n >= 0), ('n>=200', g.n >= 200), ('n>=500', g.n >= 500), ('n<200', g.n < 200)):
        q = g[m]; rs = []
        for s, h in q.groupby('seed'):
            a = h.injected - h.injected.mean(); b = h.recovered - h.recovered.mean(); rs.append(np.corrcoef(a, b)[0, 1])
        print(B, lab, 'types', q.type.nunique(), 'r per seed', np.round(rs, 2), 'slope', round(np.polyfit(q.injected, q.recovered, 1)[0], 2))
