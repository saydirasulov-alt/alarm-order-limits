"""G3 (pre-registered in A2_PROTOCOL.md): hop-differenced direction test on 24V/25V.
D_ce = median lag(hop 1) - median lag(hop 0); lag = t_e - t_c to the nearest type-e event within W = 300 s on devices at exactly hop h.
Usage: python3 G3_HOP_DIFF.py <huawei root>  -> G3_edges_<net>_<period>.csv, G3_HOP_DIFF.md"""
import sys, numpy as np, pandas as pd
from scipy.sparse.csgraph import shortest_path
from scipy.stats import binomtest
U = sys.argv[1]; W = 300.0; MINN = 20
E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[E.n_untied >= 20].copy()
E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
def lags_for(d, hopmat, c, e, maxh=2):
    """nearest type-e event at exactly hop h from each type-c event; returns {h: array of lags}."""
    out = {h: [] for h in range(maxh + 1)}
    ce = d[d.alarm_id == c]; ee = d[d.alarm_id == e]
    if ce.empty or ee.empty: return {h: np.array([]) for h in out}
    byd = {v: np.sort(g.start_timestamp.values.astype(float)) for v, g in ee.groupby('device_id')}
    edev = np.array(list(byd.keys()))
    for u, g in ce.groupby('device_id'):
        hs = hopmat[u, edev]
        for h in range(maxh + 1):
            devs = edev[hs == h]
            if len(devs) == 0: continue
            tt = np.sort(np.concatenate([byd[v] for v in devs]))
            for t in g.start_timestamp.values.astype(float):
                i = np.searchsorted(tt, t); cand = []
                if i < len(tt): cand.append(tt[i] - t)
                if i > 0: cand.append(tt[i - 1] - t)
                if cand:
                    l = min(cand, key=abs)
                    if abs(l) <= W: out[h].append(l)
    return {h: np.array(v) for h, v in out.items()}
def acc(signs):
    s = np.asarray(signs, float); return float(np.mean(np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5)))) if len(s) else np.nan
md = ["# G3: hop-differenced direction test (pre-registered)", ""]; verdict = {}
for name in ('24V_439N_Microwave', '25V_474N_Microwave'):
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False)
    Tp = np.load(f'{P}/Topology.npy'); hop = shortest_path(Tp > 0, unweighted=True, directed=False)
    hop[np.isinf(hop)] = 99; hop = hop.astype(int)
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); day = (d.start_timestamp - t0) / 86400
    sub = E[E.network == name]
    rev = set(map(tuple, sub[(sub.forward_share < 0.5) & (sub.p < 0.01)][['cause', 'effect']].values))
    fwd = set(map(tuple, sub[(sub.forward_share > 0.5) & (sub.p < 0.01)][['cause', 'effect']].values))
    for period, m in (('train', day < 3), ('test', day >= 3)):
        dd = d[m]; rows = []
        for c, e in zip(*np.where(D)):
            L = lags_for(dd, hop, int(c), int(e))
            n0, n1, n2 = len(L[0]), len(L[1]), len(L[2])
            m0 = np.median(L[0]) if n0 else np.nan; m1 = np.median(L[1]) if n1 else np.nan; m2 = np.median(L[2]) if n2 else np.nan
            rows.append(dict(cause=int(c), effect=int(e), n_h0=n0, n_h1=n1, n_h2=n2, med_h0=m0, med_h1=m1, med_h2=m2,
                             D=m1 - m0, D2=m2 - m0, eligible=n0 >= MINN and n1 >= MINN, eligible2=n0 >= MINN and n2 >= MINN,
                             set_b=(int(c), int(e)) in rev, set_c=(int(c), int(e)) in fwd))
        R = pd.DataFrame(rows); R.to_csv(f'G3_edges_{name}_{period}.csv', index=False)
        A = R[R.eligible]; B = A[A.set_b]; Cc = A[A.set_c]; A2 = R[R.eligible2]
        res = dict(n_a=len(A), hop_acc_a=acc(A.D), raw_acc_a=acc(A.med_h0), abst_hop=float((A.D == 0).mean()) if len(A) else np.nan,
                   abst_raw=float((A.med_h0 == 0).mean()) if len(A) else np.nan,
                   n_b=len(B), hop_acc_b=acc(B.D), raw_acc_b=acc(B.med_h0), n_c=len(Cc), hop_acc_c=acc(Cc.D), raw_acc_c=acc(Cc.med_h0),
                   n_a2=len(A2), hop2_acc_a=acc(A2.D2))
        if period == 'train':
            verdict[name] = (res['hop_acc_b'] >= 0.65) and (res['hop_acc_a'] >= res['raw_acc_a'])
        md += [f"## {name} — {period}", "", pd.DataFrame([res]).round(3).to_markdown(index=False), ""]
        print(name, period, res, flush=True)
go = all(verdict.values())
md += [f"Pre-registered decision (training period, both networks: hop accuracy on reversed-order edges >= 0.65 AND hop accuracy on all >= raw-order accuracy): "
       f"**{'GO — hop differencing is a usable identification source' if go else 'NO-GO for hop differencing'}** (per network: {verdict})", "",
       "Accuracy counts D = 0 as 0.5. Raw order = sign of median hop-0 lag. Test period is a replication and does not enter the decision."]
open('G3_HOP_DIFF.md', 'w').write('\n'.join(md)); print('\n'.join(md))
