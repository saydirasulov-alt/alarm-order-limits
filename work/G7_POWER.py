"""G7 (pre-registered): synthetic power analysis on real 24V/25V DAG + topology. Usage: python3 G7_POWER.py <huawei root>"""
import sys, numpy as np, pandas as pd
from OTH import simulate, fit, neighbourhoods
U = sys.argv[1]; rows = []
for name, Bhat in (('24V_439N_Microwave', 19.0), ('25V_474N_Microwave', 22.0)):
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D)
    A = np.load(f'{P}/Topology.npy') > 0; n = len(A); N = neighbourhoods(A, True); msz = np.mean([len(x) for x in N])
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); real3 = int(((d.start_timestamp - t0) / 86400 < 3).sum())
    outdeg = D.sum(1); alpha = np.zeros((K, K))
    for c, e in zip(*np.where(D)): alpha[e, c] = 0.3 / (outdeg[c] * msz)
    # branching factor for mean-count calibration: total events = roots * (I - alpha*msz)^-1 summed
    Gm = alpha * msz; amp = np.linalg.inv(np.eye(K) - Gm).sum(0).mean()
    for days in (3, 12):
        for seed in (0, 1):
            rng = np.random.default_rng(seed); T = days * 86400.0
            mu = np.full(K, real3 / (3 * 86400.0) / (n * K * amp))
            off = rng.uniform(-Bhat, Bhat, K); off -= off.mean()
            t, a, u = simulate(A, mu, alpha, 1 / 40, T, off, rng); t = t - t.min()
            # observed-order reversal of true edges (same device, nearest within 300 s)
            rev = []
            for c, e in zip(*np.where(D)):
                tc = np.sort(t[a == c]); te = np.sort(t[a == e])
                if len(tc) < 5 or len(te) < 5: continue
                lags = []
                for v in np.unique(u[a == c]):
                    x = np.sort(t[(a == c) & (u == v)]); y = np.sort(t[(a == e) & (u == v)])
                    if len(y) == 0: continue
                    i = np.searchsorted(y, x); l1 = y[np.clip(i, 0, len(y) - 1)] - x; l0 = y[np.clip(i - 1, 0, len(y) - 1)] - x
                    l = np.where(np.abs(l1) < np.abs(l0), l1, l0); lags.append(l[np.abs(l) <= 300])
                lags = np.concatenate(lags) if lags else np.array([])
                if len(lags) >= 10 and np.median(lags) < 0: rev.append((c, e))
            for offs in (True, False):
                al, o, f, npairs = fit(t, a, u, N, n, K, T, offsets=offs)
                S = al.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]; NT = int(D.sum())
                sel = np.zeros_like(y); sel[np.argsort(-s)[:NT]] = True; tp = int((sel & y).sum())
                rows.append(dict(network=name, days=days, seed=seed, offsets=offs, events=len(t), real_3day_events=real3, F1_at_kE=2 * tp / (2 * NT),
                                 dir_acc_true=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])), n_rev_obs=len(rev),
                                 dir_acc_rev_obs=float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if rev else np.nan))
                print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('G7_results.csv', index=False)
M = R[R.offsets].groupby(['network', 'days']).F1_at_kE.mean().unstack()
f3, f12 = M[3], M[12]
if (f3 >= 0.60).all(): v = 'sample size is NOT the explanation; model mismatch'
elif (f3 < 0.40).all() and (f12 >= 0.60).all(): v = 'sample size'
else: v = 'inconclusive'
md = ["# G7: synthetic power analysis (real DAG + topology, OTH)", "", R.round(3).to_markdown(index=False), "", "Mean OTH F1 (offsets on):", "", M.round(3).to_markdown(), "",
      f"Pre-registered decision: **{v}**"]
open('G7_POWER.md', 'w').write('\n'.join(md)); print('\n'.join(md))
