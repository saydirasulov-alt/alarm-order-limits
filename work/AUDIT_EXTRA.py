"""Extra analyses requested by the deep review (exploratory): F1 at k=|D| for ranking estimators, cross-estimator agreement,
Wilson intervals for Table 2, Benjamini-Hochberg counts for the edge-order tests. Output: AUDIT_EXTRA.md"""
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
H = sys.argv[1]; out = ["# Extra analyses for the deep review (exploratory)", ""]
nets = {'18V_55N_Wireless': (38, 'hop0'), '24V_439N_Microwave': (79, 'hop1'), '25V_474N_Microwave': (70, 'hop1')}
def topk(S, k):
    K = len(S); S = S.astype(float).copy(); np.fill_diagonal(S, -np.inf); G = np.zeros(K * K, bool); G[np.argsort(-S.ravel())[:k]] = True; return G.reshape(K, K)
def f1(G, D): return 2 * (G & D).sum() / (G.sum() + D.sum())
rows, agr = [], []
for n, (k, hop) in nets.items():
    D = np.load(f'{H}/{n}/{n}/DAG.npy').astype(bool); np.fill_diagonal(D, False); r = int(D.sum())
    sc = {'OTH offsets': np.load(f'G5_alpha_{n}_off.npy').T, 'OTH no offsets': np.load(f'G5_alpha_{n}_nooff.npy').T,
          'NPHC pooled': np.load(f'G2_G_{n}_H300.npy').T, 'SHP': np.load(f'G10_SHP_alpha_{n}_dt5.npy')}
    thp = np.load(f'thp_graph_{n}_holdout_{hop}_delta0.1.npy').astype(bool); np.fill_diagonal(thp, False)
    gk = {'THP': thp}
    for m, S in sc.items():
        gk[m] = topk(S, k); rows.append(dict(network=n, method=m, k_THP=k, F1_at_kTHP=f1(gk[m], D), ref_edges=r, F1_at_kref=f1(topk(S, r), D)))
    rows.append(dict(network=n, method='THP', k_THP=k, F1_at_kTHP=f1(thp, D), ref_edges=r, F1_at_kref=np.nan))
    ms = list(gk)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            a, b = gk[ms[i]], gk[ms[j]]; agr.append(dict(network=n, a=ms[i], b=ms[j], jaccard=(a & b).sum() / (a | b).sum()))
    for m, g in gk.items(): agr.append(dict(network=n, a=m, b='expert DAG', jaccard=(g & D).sum() / (g | D).sum()))
R = pd.DataFrame(rows); A = pd.DataFrame(agr)
out += ["## F1 at k = k_THP and at k = |reference|", "", R.round(3).to_markdown(index=False), "",
        "## Agreement (Jaccard of top-k_THP edge sets) between estimators and with the expert DAG", ""]
S = A.assign(pair=np.where(A.b == 'expert DAG', 'with expert DAG', 'between estimators')).groupby(['network', 'pair']).jaccard.agg(['mean', 'min', 'max']).reset_index()
out += [S.round(3).to_markdown(index=False), "", A.round(3).to_markdown(index=False), ""]
T2 = {'Patent rule': (3, 1), 'SHP': (5, 3), 'THP, converged': (6, 3), 'OTH without offsets': (16, 11), 'NPHC, pooled': (13, 15), 'NPHC, ego-networks': (16, 14),
      'OTH with offsets': (16, 15), 'OTH, held-out selection': (16, 15)}
tr = []
for m, (a, b) in T2.items():
    l1, h1 = proportion_confint(a, 24, method='wilson'); l2, h2 = proportion_confint(b, 27, method='wilson')
    tr.append(dict(estimator=m, v24=f'{a/24:.2f} [{l1:.2f}, {h1:.2f}]', v25=f'{b/27:.2f} [{l2:.2f}, {h2:.2f}]'))
out += ["## Table 2 with Wilson 95% intervals (24V n = 24, 25V n = 27)", "", pd.DataFrame(tr).to_markdown(index=False), ""]
E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[E.n_untied >= 20].copy(); E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
bh = []
for n in nets:
    s = E[E.network == n]; rej = multipletests(s.p, alpha=0.05, method='fdr_bh')[0]
    bh.append(dict(network=n, tested=len(s), raw_fwd=int(((s.p < 0.01) & (s.forward_share > .5)).sum()), raw_rev=int(((s.p < 0.01) & (s.forward_share < .5)).sum()),
                   BH_fwd=int((rej & (s.forward_share > .5)).sum()), BH_rev=int((rej & (s.forward_share < .5)).sum())))
out += ["## Edge-order tests: uncorrected p < 0.01 vs Benjamini-Hochberg q < 0.05", "", pd.DataFrame(bh).to_markdown(index=False)]
open('AUDIT_EXTRA.md', 'w').write('\n'.join(out)); print('\n'.join(out))
