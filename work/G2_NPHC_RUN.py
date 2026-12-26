"""G2 (pre-registered in A2_PROTOCOL.md): NPHC on the holdout training periods of 18V/24V/25V, alarms pooled per type.
Usage: python3 G2_NPHC_RUN.py <huawei root>   -> G2_NPHC_results.csv, G2_NPHC.md, G2_G_<net>_H<H>.npy"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
from NPHC import cumulants, fit
U = sys.argv[1]
NETS = {'18V_55N_Wireless': 120.0, '24V_439N_Microwave': 3.0, '25V_474N_Microwave': 3.0}
thp = {'18V_55N_Wireless': (38, 0.5234), '24V_439N_Microwave': (79, 0.3519), '25V_474N_Microwave': (70, 0.2661)}   # PKG10_SUMMARY.md
E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[E.n_untied >= 20].copy()
E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
rows = []
for name, trd in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < trd]
    T = float(d.start_timestamp.max() - t0) + 1.0
    present = sorted(int(a) for a in d.alarm_id.unique() if a < K)
    seqs = [np.sort((d[d.alarm_id == a].start_timestamp.values - t0).astype(float)) for a in present]
    rev = E[(E.network == name) & (E.forward_share < 0.5) & (E.p < 0.01)][['cause', 'effect']].values
    fwd = E[(E.network == name) & (E.forward_share > 0.5) & (E.p < 0.01)][['cause', 'effect']].values
    for H in (300.0, 60.0, 900.0):
        Lam, C, Kc = cumulants(seqs, T, H); Gp, f = fit(Lam, C, Kc)
        G = np.zeros((K, K)); ix = np.array(present); G[np.ix_(ix, ix)] = Gp
        S = G.T.copy(); np.fill_diagonal(S, -np.inf)            # S[c, e] = score of edge c -> e = G[e, c]
        np.save(f'G2_G_{name}_H{int(H)}.npy', G)
        mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]
        order = np.argsort(-s)
        def f1_at(k):
            sel = np.zeros_like(y); sel[order[:k]] = True; tp = int((sel & y).sum()); return 2 * tp / (k + NT), tp
        kT, thpF1 = thp[name]; f1k, tpk = f1_at(kT); f1n, tpn = f1_at(NT)
        dir_all = float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))]))
        dir_rev = float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else np.nan
        dir_fwd = float(np.mean([S[c, e] > S[e, c] for c, e in fwd])) if len(fwd) else np.nan
        rows.append(dict(network=name, H=H, primary=H == 300.0, k_THP=kT, THP_F1=thpF1, NPHC_F1_at_kTHP=f1k, TP_at_kTHP=tpk,
                         NPHC_F1_at_kexpert=f1n, AUPRC=average_precision_score(y, s), prevalence=y.mean(),
                         dir_acc_all=dir_all, n_rev=len(rev), dir_acc_reversed_order=dir_rev, n_fwd=len(fwd), dir_acc_forward_order=dir_fwd, loss=f))
        print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('G2_NPHC_results.csv', index=False)
P = R[R.primary]; mw = P[P.network != '18V_55N_Wireless']
solves = bool(((mw.NPHC_F1_at_kTHP >= mw.THP_F1 + 0.05) & (mw.dir_acc_reversed_order >= 0.60)).all())
md = ["# G2: NPHC (order-free cumulant estimator) on holdout training periods", "", R.round(3).to_markdown(index=False), "",
      f"Pre-registered decision (primary H = 300 s, both microwave networks need F1@k_THP >= THP F1 + 0.05 AND reversed-order direction accuracy >= 0.60): "
      f"**{'NPHC ALREADY SOLVES the microwave case' if solves else 'NPHC does NOT solve the microwave case; method direction stays motivated'}**", "",
      "NPHC is a mandatory baseline either way. H = 60 s and 900 s are sensitivity runs and do not enter the decision."]
open('G2_NPHC.md', 'w').write('\n'.join(md)); print('\n'.join(md))
