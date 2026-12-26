"""G9 (pre-registered): OTH beta/lambda selection by held-out NLL, no DAG. Usage: python3 G9_SELECT.py <huawei root>"""
import sys, time, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
from OTH import fit, heldout_nll, neighbourhoods
U = sys.argv[1]
NETS = {'18V_55N_Wireless': (120.0, 38, 0.5234, False), '24V_439N_Microwave': (3.0, 79, 0.3519, True), '25V_474N_Microwave': (3.0, 70, 0.2661, True)}
E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[E.n_untied >= 20].copy()
E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
import os
rows = pd.read_csv('G9_results.csv').to_dict('records') if os.path.exists('G9_results.csv') else []
done = {(r['network'], int(r['beta_inv_s']), float(r['l1'])) for r in rows}
for name, (trd, kT, thpF1, topo) in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    dd = pd.read_csv(f'{P}/Alarm.csv'); t0 = dd.start_timestamp.min(); day = (dd.start_timestamp - t0) / 86400
    n_dev = int(dd.device_id.max()) + 1; A = np.load(f'{P}/Topology.npy') > 0 if topo else np.zeros((n_dev, n_dev), bool); N = neighbourhoods(A, topo)
    tr, te = dd[day < trd], dd[day >= trd]
    ttr = (tr.start_timestamp - t0).values.astype(float); Ttr = ttr.max() + 1
    tte = (te.start_timestamp - te.start_timestamp.min()).values.astype(float); Tte = tte.max() + 1
    sub = E[E.network == name]; rev = sub[(sub.forward_share < 0.5) & (sub.p < 0.01)][['cause', 'effect']].values
    for beta in (1 / 30, 1 / 60, 1 / 120, 1 / 300):
        win = max(600.0, 4 / beta)
        for l1 in (1e-4, 1e-3, 1e-2):
            if (name, round(1 / beta), l1) in done: continue
            t1 = time.time()
            al, o, f, npairs, mu = fit(ttr, tr.alarm_id.values, tr.device_id.values, N, n_dev, K, Ttr, True, l1=l1, exact_comp=True, win=win, beta=beta, return_mu=True)
            h = heldout_nll(al, o, mu, tte, te.alarm_id.values, te.device_id.values, N, n_dev, K, Tte, beta=beta, win=win)
            S = al.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]
            sel = np.zeros_like(y); sel[np.argsort(-s)[:kT]] = True; tp = int((sel & y).sum())
            rows.append(dict(network=name, beta_inv_s=round(1 / beta), l1=l1, win=win, heldout_nll=h, THP_F1=thpF1, F1_at_kTHP=2 * tp / (kT + NT),
                             AUPRC=average_precision_score(y, s), dir_acc_all=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])),
                             dir_acc_rev=float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else np.nan, secs=round(time.time() - t1)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv('G9_results.csv', index=False)
R = pd.DataFrame(rows); best = R.loc[R.groupby('network').heldout_nll.idxmin()]
wins = int((best.F1_at_kTHP >= best.THP_F1).sum())
md = ["# G9: OTH settings selected by held-out NLL (no DAG used for selection)", "", "## Selected cells", "", best.round(4).to_markdown(index=False), "",
      f"Pre-registered decision: OTH-selected F1 >= THP on {wins}/3 networks -> **{'real-data method claim' if wins >= 2 else 'no real-data method claim'}**", "",
      "## All cells (transparency only; not used for selection)", "", R.round(4).to_markdown(index=False)]
open('G9_SELECT.md', 'w').write('\n'.join(md)); print('\n'.join(md[:12]))
