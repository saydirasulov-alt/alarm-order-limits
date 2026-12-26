"""G4 (pre-registered): ego-network (hop<=1) and per-device (hop 0) NPHC on 24V/25V training periods.
Usage: python3 G4_EGO_NPHC.py <huawei root>  -> G4_results.csv, G4_EGO_NPHC.md"""
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
from NPHC import cumulants, fit
U = sys.argv[1]
thp = {'24V_439N_Microwave': (79, 0.3519), '25V_474N_Microwave': (70, 0.2661)}
E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[E.n_untied >= 20].copy()
E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
rows = []
for name, (kT, thpF1) in thp.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    A = np.load(f'{P}/Topology.npy') > 0
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < 3.0]
    T = float(d.start_timestamp.max() - t0) + 1.0
    ev = {(u, a): np.sort((g.start_timestamp.values - t0).astype(float)) for (u, a), g in d.groupby(['device_id', 'alarm_id'])}
    sub = E[E.network == name]; rev = sub[(sub.forward_share < 0.5) & (sub.p < 0.01)][['cause', 'effect']].values
    for variant in ('ego', 'hop0'):
        for H in (300.0, 60.0, 900.0):
            Ls, Cs, Ks = [], [], []
            for u in range(len(A)):
                devs = [u] + (list(np.where(A[u])[0]) if variant == 'ego' else [])
                seqs = []
                for a in range(K):
                    parts = [ev[(v, a)] for v in devs if (v, a) in ev]
                    seqs.append(np.sort(np.concatenate(parts)) if parts else np.array([]))
                if sum(len(s) for s in seqs) == 0: continue
                Lam, C, Kc = cumulants(seqs, T, H); Ls.append(Lam); Cs.append(C); Ks.append(Kc)
            Lam, C, Kc = np.mean(Ls, 0), np.mean(Cs, 0), np.mean(Ks, 0)
            pres = Lam > 0; ix = np.where(pres)[0]
            Gp, f = fit(Lam[ix], C[np.ix_(ix, ix)], Kc[np.ix_(ix, ix)])
            G = np.zeros((K, K)); G[np.ix_(ix, ix)] = Gp; np.save(f'G4_G_{name}_{variant}_H{int(H)}.npy', G)
            S = G.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]; order = np.argsort(-s)
            sel = np.zeros_like(y); sel[order[:kT]] = True; tp = int((sel & y).sum())
            rows.append(dict(network=name, variant=variant, H=H, primary=(variant == 'ego' and H == 300.0), THP_F1=thpF1,
                             F1_at_kTHP=2 * tp / (kT + NT), TP=tp, AUPRC=average_precision_score(y, s), prevalence=y.mean(),
                             dir_acc_all=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])),
                             dir_acc_reversed_order=float(np.mean([S[c, e] > S[e, c] for c, e in rev])), n_rev=len(rev), n_egos=len(Ls)))
            print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('G4_results.csv', index=False)
Pm = R[R.primary]; go = bool(((Pm.F1_at_kTHP >= Pm.THP_F1) & (Pm.dir_acc_reversed_order >= 0.60)).all())
md = ["# G4: topology-aware (ego-network) NPHC", "", R.round(3).to_markdown(index=False), "",
      f"Pre-registered decision (ego, H = 300 s, both networks: F1@k_THP >= THP F1 AND reversed-order direction accuracy >= 0.60): **{'GO' if go else 'NO-GO'}**"]
open('G4_EGO_NPHC.md', 'w').write('\n'.join(md)); print('\n'.join(md))
