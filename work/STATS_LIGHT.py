"""Exploratory, no new fits: edge-bootstrap intervals for graph F1 of THP (own graph) and OTH on nine networks, and paired tests across networks.
OTH scores: Huawei G5 fits (beta^-1 = 60 s, with offsets; identical F1 under the consistent objective), CSL held-out-selected fits (G12)."""
import sys, glob, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
H = sys.argv[1]; C = sys.argv[2]; rng = np.random.default_rng(0); B = 5000; rows = []
def topk(S, k):
    K = len(S); s = S.astype(float).copy(); np.fill_diagonal(s, -np.inf); G = np.zeros(K * K, bool); G[np.argsort(-s.ravel())[:k]] = True; return G.reshape(K, K)
def boot(Gs, D):
    K = len(D); m = ~np.eye(K, dtype=bool); y = D[m]; P = [g[m] for g in Gs]; idx = rng.integers(0, len(y), (B, len(y))); out = []
    for p in P:
        tp = (p & y)[idx].sum(1); out.append(2 * tp / np.maximum(p[idx].sum(1) + y[idx].sum(1), 1))
    return out
nets = [('18V', f'{H}/18V_55N_Wireless/18V_55N_Wireless/DAG.npy', 'thp_graph_18V_55N_Wireless_holdout_hop0_delta0.1.npy', 'G5_alpha_18V_55N_Wireless_off.npy'),
        ('24V', f'{H}/24V_439N_Microwave/24V_439N_Microwave/DAG.npy', 'thp_graph_24V_439N_Microwave_holdout_hop1_delta0.1.npy', 'G5_alpha_24V_439N_Microwave_off.npy'),
        ('25V', f'{H}/25V_474N_Microwave/25V_474N_Microwave/DAG.npy', 'thp_graph_25V_474N_Microwave_holdout_hop1_delta0.1.npy', 'G5_alpha_25V_474N_Microwave_off.npy')]
S12 = pd.read_csv('G12_summary.csv')
for k in range(1, 7):
    b = int(S12[S12.ds == k].OTH_sel_binv.iloc[0]); nets.append((f'CSL{k}', f'{C}/CSL_ds{k}/CSL_ds{k}/DAG.npy', glob.glob(f'G12/server/thp_graph_CSL_ds{k}_holdout_hop*_delta0.1.npy')[0], f'G12/server/G12_OTH_alpha_ds{k}_b{b}_off.npy'))
for name, dp, tp, op in nets:
    D = np.load(dp, allow_pickle=False) == 1; np.fill_diagonal(D, False); T = np.load(tp).astype(bool); np.fill_diagonal(T, False); S = np.load(op).T; r = int(D.sum()); kT = int(T.sum())
    Or, Ok = topk(S, r), topk(S, kT); f = lambda G: 2 * (G & D).sum() / (G.sum() + D.sum()); bt, bor, bok = boot([T, Or, Ok], D)
    ci = lambda x: f'[{np.percentile(x, 2.5):.2f}, {np.percentile(x, 97.5):.2f}]'
    rows.append(dict(network=name, r=r, k_THP=kT, THP=f(T), THP_ci=ci(bt), OTH_at_r=f(Or), OTH_at_r_ci=ci(bor), diff_r=f(Or) - f(T), diff_r_ci=ci(bor - bt),
                     OTH_at_kTHP=f(Ok), diff_kTHP=f(Ok) - f(T), diff_kTHP_ci=ci(bok - bt)))
R = pd.DataFrame(rows); R.to_csv('STATS_LIGHT.csv', index=False)
out = ["# Edge-bootstrap intervals and paired tests (exploratory; no new fits)", "", R.round(3).to_markdown(index=False), ""]
for col in ('diff_r', 'diff_kTHP'):
    d = R[col].values; w = wilcoxon(d); pos = int((d > 0).sum()); out.append(f"- {col}: OTH better on {pos}/9 networks; Wilcoxon signed-rank p = {w.pvalue:.3f}; sign test p = {binomtest(pos, 9, 0.5).pvalue:.3f}; mean difference {d.mean():+.3f}")
out += ["", "Edge bootstrap resamples the K(K-1) ordered type pairs; it reflects the finite number of candidate edges, not sampling variability of the logs (no refits)."]
open('STATS_LIGHT.md', 'w').write('\n'.join(out)); print('\n'.join(out))
