"""G12 shared: data loading (first half of span), order audit on reference edges, evaluation at k = |reference edges|."""
import numpy as np, pandas as pd
from scipy.stats import binomtest
import os; S = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'csl')
TRD = {1: 3.5, 2: 3.5, 3: 3.5, 4: 13.5, 5: 3.5, 6: 15.5}; W = 300.0
def load(k, part='fit'):
    n = f'CSL_ds{k}'; P = f'{S}/{n}/{n}'
    D = np.load(f'{P}/DAG.npy', allow_pickle=False) == 1; np.fill_diagonal(D, False)
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); day = (d.start_timestamp - t0) / 86400
    d = d[day < TRD[k]] if part == 'fit' else d[day >= TRD[k]]
    d = d.assign(t=(d.start_timestamp - t0).astype(float)); return D, d, P
def order_audit(D, d):
    """nearest same-device lag (|lag| <= W) for each reference edge; forward share among untied lags; binomial test."""
    by = {a: {v: np.sort(g.t.values) for v, g in ga.groupby('device_id')} for a, ga in d.groupby('alarm_id')}
    rows = []
    for c, e in zip(*np.where(D)):
        lags = []
        for v, tc in by.get(c, {}).items():
            te = by.get(e, {}).get(v)
            if te is None: continue
            i = np.searchsorted(te, tc); a = te[np.clip(i, 0, len(te) - 1)] - tc; b = te[np.clip(i - 1, 0, len(te) - 1)] - tc
            l = np.where(np.abs(a) < np.abs(b), a, b); lags.append(l[np.abs(l) <= W])
        l = np.concatenate(lags) if lags else np.array([]); u = l[l != 0]; nf = int((u > 0).sum())
        p = binomtest(nf, len(u), 0.5).pvalue if len(u) else 1.0
        rows.append(dict(cause=int(c), effect=int(e), n=len(l), n_untied=len(u), tie_share=1 - len(u) / len(l) if len(l) else np.nan,
                         forward_share=nf / len(u) if len(u) else np.nan, p=p,
                         status='reversed' if len(u) >= 20 and p < 0.01 and nf / len(u) < 0.5 else ('forward' if len(u) >= 20 and p < 0.01 else 'ns')))
    return pd.DataFrame(rows)
def evaluate(Sc, D, audit, graph=None):
    K = len(D); Sc = Sc.astype(float).copy(); np.fill_diagonal(Sc, 0.0); NT = int(D.sum()); m = ~np.eye(K, dtype=bool)
    s, y = Sc[m], D[m]; pos = np.where(s > 0)[0]; sel = pos[np.argsort(-s[pos])][:NT]; tp = int(y[sel].sum())
    out = dict(n_ref=NT, n_scored=len(pos), F1_at_k=2 * tp / (len(sel) + NT))
    if graph is not None:
        g = graph.astype(bool).copy(); np.fill_diagonal(g, False); t = int((g & D).sum()); out.update(own_edges=int(g.sum()), own_F1=2 * t / (int(g.sum()) + NT))
    out['dir_acc_all'] = float(np.mean([Sc[c, e] > Sc[e, c] for c, e in zip(*np.where(D))]))
    rev = audit[audit.status == 'reversed'][['cause', 'effect']].values; out['n_rev'] = len(rev)
    out['dir_acc_rev'] = float(np.mean([Sc[c, e] > Sc[e, c] for c, e in rev])) if len(rev) else np.nan
    return out
