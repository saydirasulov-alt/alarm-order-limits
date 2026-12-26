"""G6 (pre-registered): Certified Orientation Test on expert edges, training periods. Usage: python3 G6_COT.py <huawei root>"""
import sys, numpy as np, pandas as pd
from scipy.stats import poisson
U = sys.argv[1]; W = 300.0; ETA = 1.0; NSH = 20; BS = [0, 5, 10, 20, 30, 45, 60]
NETS = {'18V_55N_Wireless': (120.0, 46.0), '24V_439N_Microwave': (3.0, 19.0), '25V_474N_Microwave': (3.0, 22.0)}
rng = np.random.default_rng(0)
def nearest_lags(tc_by, te_by, T, shift=None):
    out = []
    for v, tc in tc_by.items():
        te = te_by.get(v)
        if te is None: continue
        if shift is not None: te = np.sort((te + shift[v]) % T)
        i = np.searchsorted(te, tc); a = te[np.clip(i, 0, len(te) - 1)] - tc; b = te[np.clip(i - 1, 0, len(te) - 1)] - tc
        l = np.where(np.abs(a) < np.abs(b), a, b); out.append(l[np.abs(l) <= W])
    return np.concatenate(out) if out else np.array([])
def bh(p, q=0.05):
    p = np.asarray(p); n = len(p); o = np.argsort(p); thr = q * np.arange(1, n + 1) / n
    ok = p[o] <= thr; k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    r = np.zeros(n, bool); r[o[:k]] = True; return r
rows, sumr = [], []
for name, (trd, Bhat) in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False)
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < trd]
    d = d.assign(t=(d.start_timestamp - t0).astype(float)); T = float(d.t.max()) + 1.0
    by = {a: {v: np.sort(g.t.values) for v, g in ga.groupby('device_id')} for a, ga in d.groupby('alarm_id')}
    devs = d.device_id.unique(); shifts = [{v: rng.uniform(3600, T - 3600) for v in devs} for _ in range(NSH)]
    edges = list(zip(*np.where(D))); L, NUL = {}, {}
    for c, e in edges:
        tc, te = by.get(int(c), {}), by.get(int(e), {})
        L[(c, e)] = nearest_lags(tc, te, T); NUL[(c, e)] = [nearest_lags(tc, te, T, s) for s in shifts]
    for B in BS:
        thr = 2 * B + ETA; pv, keys = [], []
        for c, e in edges:
            l = L[(c, e)]; npl = np.mean([np.sum(x > thr) for x in NUL[(c, e)]]); nmi = np.mean([np.sum(x < -thr) for x in NUL[(c, e)]])
            Np, Nm = int(np.sum(l > thr)), int(np.sum(l < -thr))
            pv += [poisson.sf(Np - 1, max(npl, 1e-9)), poisson.sf(Nm - 1, max(nmi, 1e-9))]; keys += [(c, e, '+', Np, npl), (c, e, '-', Nm, nmi)]
        sig = bh(pv)
        for k in range(0, len(keys), 2):
            c, e = keys[k][0], keys[k][1]; sp, sm = sig[k], sig[k + 1]
            call = 'c->e' if sp and not sm else ('e->c' if sm and not sp else ('both' if sp and sm else 'undetermined'))
            l = L[(c, e)]; med = np.median(l) if len(l) else 0.0
            rows.append(dict(network=name, B=B, cause=int(c), effect=int(e), n_lags=len(l), N_plus=keys[k][3], null_plus=keys[k][4],
                             N_minus=keys[k + 1][3], null_minus=keys[k + 1][4], p_plus=pv[k], p_minus=pv[k + 1], call=call, median_lag=med))
        R = pd.DataFrame([r for r in rows if r['network'] == name and r['B'] == B]); cert = R[R.call.isin(['c->e', 'e->c'])]
        naive = np.mean(np.where(R.median_lag > 0, 1.0, np.where(R.median_lag < 0, 0.0, 0.5)))
        sumr.append(dict(network=name, B=B, B_hat=Bhat, expert_edges=len(R), certified=len(cert), certified_share=len(cert) / len(R),
                         certified_precision=float((cert.call == 'c->e').mean()) if len(cert) else np.nan, both=int((R.call == 'both').sum()),
                         naive_order_precision=naive))
        print(sumr[-1], flush=True)
pd.DataFrame(rows).to_csv('G6_COT_edges.csv', index=False); S = pd.DataFrame(sumr); S.to_csv('G6_COT_summary.csv', index=False)
E1 = bool(all((r.certified_precision >= r.naive_order_precision) for r in S[S.B > 0].itertuples() if r.certified > 0))
at = [S[(S.network == n) & (S.B == min(BS, key=lambda b: abs(b - bh_)))].iloc[0] for n, (_, bh_) in NETS.items()]
succ = E1 and all((r.certified >= 5) and (r.certified_precision >= 0.80) for r in at)
md = ["# G6: Certified Orientation Test (pre-registered)", "", S.round(3).to_markdown(index=False), "",
      f"E1 (certified precision >= naive precision for every B > 0 with certified edges): {E1}",
      "At B nearest B_hat: " + "; ".join(f"{r.network}: B={r.B}, certified {r.certified}, precision {r.certified_precision:.3f}" for r in at),
      f"Pre-registered success criterion: **{'MET — COT is a method claim' if succ else 'NOT MET — COT reported as diagnostic only'}**"]
open('G6_COT.md', 'w').write('\n'.join(md)); print('\n'.join(md))
