"""G5 (pre-registered): OTH and its no-offset ablation on training periods. Usage: python3 G5_OTH_RUN.py <huawei root>"""
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
from OTH import fit, neighbourhoods
U = sys.argv[1]
NETS = {'18V_55N_Wireless': (120.0, 38, 0.5234, False), '24V_439N_Microwave': (3.0, 79, 0.3519, True), '25V_474N_Microwave': (3.0, 70, 0.2661, True)}
E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[E.n_untied >= 20].copy()
E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
rows = []
for name, (trd, kT, thpF1, topo) in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < trd]
    n_dev = int(pd.read_csv(f'{P}/Alarm.csv', usecols=['device_id']).device_id.max()) + 1
    A = np.load(f'{P}/Topology.npy') > 0 if topo else np.zeros((n_dev, n_dev), bool)
    N = neighbourhoods(A, topo); T = float(d.start_timestamp.max() - t0) + 1.0
    sub = E[E.network == name]; rev = sub[(sub.forward_share < 0.5) & (sub.p < 0.01)][['cause', 'effect']].values
    for offs in (True, False):
        al, o, f, npairs = fit((d.start_timestamp - t0).values.astype(float), d.alarm_id.values, d.device_id.values, N, n_dev, K, T, offsets=offs)
        np.save(f'G5_alpha_{name}_{"off" if offs else "nooff"}.npy', al); np.save(f'G5_offsets_{name}_{"off" if offs else "nooff"}.npy', o)
        S = al.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]; order = np.argsort(-s)
        sel = np.zeros_like(y); sel[order[:kT]] = True; tp = int((sel & y).sum())
        rows.append(dict(network=name, offsets=offs, THP_F1=thpF1, F1_at_kTHP=2 * tp / (kT + NT), TP=tp, AUPRC=average_precision_score(y, s),
                         prevalence=y.mean(), dir_acc_all=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])),
                         n_rev=len(rev), dir_acc_reversed_order=float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else np.nan,
                         offset_range_s=float(o.max() - o.min()), pairs=npairs, nll=f))
        print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('G5_results.csv', index=False)
mw = R[R.network != '18V_55N_Wireless']; on = mw[mw.offsets].set_index('network'); offr = mw[~mw.offsets].set_index('network')
go = bool(((on.F1_at_kTHP >= on.THP_F1) & (on.dir_acc_reversed_order >= 0.60) & (on.dir_acc_reversed_order >= offr.dir_acc_reversed_order)).all())
md = ["# G5: offset-aware topological Hawkes (OTH) vs its no-offset ablation", "", R.round(3).to_markdown(index=False), "",
      f"Pre-registered decision (24V and 25V: F1@k_THP >= THP F1, reversed-order direction >= 0.60, and >= the no-offset ablation): **{'GO' if go else 'NO-GO'}**"]
open('G5_OTH.md', 'w').write('\n'.join(md)); print('\n'.join(md))
