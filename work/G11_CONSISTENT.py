"""G11 (pre-registered): G9 rerun with the consistent compensator (OTH v2, comp='consistent') in fitting and held-out NLL,
plus the no-offset ablation at the G5 setting. Usage: python3 G11_CONSISTENT.py <huawei root>"""
import sys, time, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
from OTH import fit, heldout_nll, neighbourhoods
U = sys.argv[1]
NETS = {'18V_55N_Wireless': (120.0, 38, 0.5234, False), '24V_439N_Microwave': (3.0, 79, 0.3519, True), '25V_474N_Microwave': (3.0, 70, 0.2661, True)}
E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[E.n_untied >= 20].copy()
E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
import os
rows = pd.read_csv('G11_results.csv').to_dict('records') if os.path.exists('G11_results.csv') else []
done = {(r['network'], int(r['beta_inv_s']), float(r['l1']), bool(r['offsets'])) for r in rows}
for name, (trd, kT, thpF1, topo) in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    dd = pd.read_csv(f'{P}/Alarm.csv'); t0 = dd.start_timestamp.min(); day = (dd.start_timestamp - t0) / 86400
    n_dev = int(dd.device_id.max()) + 1; A = np.load(f'{P}/Topology.npy') > 0 if topo else np.zeros((n_dev, n_dev), bool); N = neighbourhoods(A, topo)
    tr, te = dd[day < trd], dd[day >= trd]
    ttr = (tr.start_timestamp - t0).values.astype(float); Ttr = ttr.max() + 1
    tte = (te.start_timestamp - te.start_timestamp.min()).values.astype(float); Tte = tte.max() + 1
    sub = E[E.network == name]; rev = sub[(sub.forward_share < 0.5) & (sub.p < 0.01)][['cause', 'effect']].values
    cells = [(b, l, True) for b in (1 / 30, 1 / 60, 1 / 120, 1 / 300) for l in (1e-4, 1e-3, 1e-2)] + [(1 / 60, 1e-3, False)]
    for beta, l1, offs in cells:
            win = max(600.0, 4 / beta)
            if (name, round(1 / beta), l1, offs) in done: continue
            t1 = time.time()
            al, o, f, npairs, mu = fit(ttr, tr.alarm_id.values, tr.device_id.values, N, n_dev, K, Ttr, offs, l1=l1, win=win, beta=beta, return_mu=True, comp='consistent')
            h = heldout_nll(al, o, mu, tte, te.alarm_id.values, te.device_id.values, N, n_dev, K, Tte, beta=beta, win=win, comp='consistent')
            S = al.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]
            sel = np.zeros_like(y); sel[np.argsort(-s)[:kT]] = True; tp = int((sel & y).sum())
            rows.append(dict(network=name, offsets=offs, beta_inv_s=round(1 / beta), l1=l1, win=win, heldout_nll=h, THP_F1=thpF1, F1_at_kTHP=2 * tp / (kT + NT),
                             AUPRC=average_precision_score(y, s), dir_acc_all=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])),
                             dir_acc_rev=float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else np.nan, secs=round(time.time() - t1)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv('G11_results.csv', index=False)
R = pd.DataFrame(rows); on = R[R.offsets]; best = on.loc[on.groupby('network').heldout_nll.idxmin()]
wins = int((best.F1_at_kTHP >= best.THP_F1).sum())
G5 = pd.read_csv('G5_results.csv'); G9 = pd.read_csv('G9_results.csv'); g9b = G9.loc[G9.groupby('network').heldout_nll.idxmin()]
cmp = []
for n in R.network.unique():
    a = R[(R.network == n) & (R.beta_inv_s == 60) & (R.l1 == 1e-3)]
    cmp.append(dict(network=n, THP=best[best.network == n].THP_F1.iloc[0],
                    G5_off_v1=G5[(G5.network == n) & G5.offsets].F1_at_kTHP.iloc[0], G11_off=a[a.offsets].F1_at_kTHP.iloc[0],
                    G5_nooff_v1=G5[(G5.network == n) & ~G5.offsets].F1_at_kTHP.iloc[0], G11_nooff=a[~a.offsets].F1_at_kTHP.iloc[0],
                    G9_selected_v1=g9b[g9b.network == n].F1_at_kTHP.iloc[0], G11_selected=best[best.network == n].F1_at_kTHP.iloc[0],
                    G11_oracle=on[on.network == n].F1_at_kTHP.max()))
C = pd.DataFrame(cmp)
md = ["# G11: OTH with the consistent compensator (pre-registered robustness check of G5/G9)", "", "## v1 vs consistent objective (F1 at k_THP)", "", C.round(4).to_markdown(index=False), "",
      "## Selected cells (held-out NLL, consistent objective, no DAG)", "", best.round(4).to_markdown(index=False), "",
      f"Pre-registered decision: consistent-objective OTH >= THP on {wins}/3 networks -> **{'G5/G9 conclusions REVISED' if wins >= 1 else 'G5/G9 conclusions unchanged'}**", "",
      "## All cells", "", R.round(4).to_markdown(index=False)]
open('G11_CONSISTENT.md', 'w').write('\n'.join(md)); print('\n'.join(md[:16]))
