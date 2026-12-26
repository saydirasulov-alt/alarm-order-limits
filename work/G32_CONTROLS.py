"""G32 (pre-registered 2026-12-23): controls for G28. Usage: python3 G32_CONTROLS.py <huawei root> <a|b> <out.csv>"""
import sys, time, numpy as np, pandas as pd
_a = sys.argv; U, WHICH, OUTF = _a[1], _a[2], _a[3]; sys.argv = [_a[0], U, 'X', 'unused.csv', '--no-thp']
exec(open('G28_INJECT.py').read().split("rows = []")[0])
d, D, A, n_dev = load('18V_55N_Wireless', 120.0, False); K = len(D); N = neighbourhoods(A, False); tau = tau_of(D); Dm = tau.max(); NT = int(D.sum())
base = order_check(d, D, 600); test = [e for e, v in base.items() if v != 'not testable']; rows = []
def thp(x, delta):
    X = pd.DataFrame({'event': x.alarm_id.values, 'timestamp': x.start_timestamp.values.astype(float), 'node': x.device_id.values})
    m = ttpm_class()(A.astype(float), delta=delta, epsilon=1, max_hop=0, penalty='BIC', max_iter=300); m.learn(X); G = np.asarray(m.causal_matrix).astype(bool); np.fill_diagonal(G, False)
    tp = int((G & D).sum()); wrong = int((G.T & D & ~G).sum()); return int(G.sum()), 2 * tp / (int(G.sum()) + NT), tp / max(tp + wrong, 1)
if WHICH == 'a':
    for B in (30, 120):
        o = np.round(B * tau / Dm).astype(float); x = shifted(d, o); v = order_check(x, D, 600, test); T = float(x.start_timestamp.max()) + 1.0
        f1, da, oh = oth_scores(x, D, N, n_dev, T, 38, True); e, f, dr = thp(x, 0.1)
        rows.append(dict(control='aligned', B=B, delta=0.1, parent_first=sum(a == 'parent first' for a in v.values()), child_first=sum(a == 'child first' for a in v.values()), OTH_F1=f1, THP_edges=e, THP_F1=f, THP_dir=dr)); print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
else:
    for delta in (0.01, 1.0):
        for B in (0, 30):
            o = np.round(B * (Dm - tau) / Dm).astype(float); x = shifted(d, o); e, f, dr = thp(x, delta)
            rows.append(dict(control='kernel', B=B, delta=delta, THP_edges=e, THP_F1=f, THP_dir=dr)); print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
