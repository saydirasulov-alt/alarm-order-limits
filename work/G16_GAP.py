"""G16: reference-free size rule for OTH (largest relative gap of the sorted scores) vs THP's own graph, nine networks. No new fits.
Usage: python G16_GAP.py <huawei root> <csl root>   (run from work/; same score files as STATS_LIGHT.py)"""
import sys, glob, numpy as np, pandas as pd
H, C = sys.argv[1], sys.argv[2]
nets = [('18V', f'{H}/18V_55N_Wireless/18V_55N_Wireless/DAG.npy', 'thp_graph_18V_55N_Wireless_holdout_hop0_delta0.1.npy', 'G5_alpha_18V_55N_Wireless_off.npy'),
        ('24V', f'{H}/24V_439N_Microwave/24V_439N_Microwave/DAG.npy', 'thp_graph_24V_439N_Microwave_holdout_hop1_delta0.1.npy', 'G5_alpha_24V_439N_Microwave_off.npy'),
        ('25V', f'{H}/25V_474N_Microwave/25V_474N_Microwave/DAG.npy', 'thp_graph_25V_474N_Microwave_holdout_hop1_delta0.1.npy', 'G5_alpha_25V_474N_Microwave_off.npy')]
S12 = pd.read_csv('G12_summary.csv')
for k in range(1, 7):
    b = int(S12[S12.ds == k].OTH_sel_binv.iloc[0]); nets.append((f'CSL{k}', f'{C}/CSL_ds{k}/CSL_ds{k}/DAG.npy', glob.glob(f'G12/server/thp_graph_CSL_ds{k}_holdout_hop*_delta0.1.npy')[0], f'G12/server/G12_OTH_alpha_ds{k}_b{b}_off.npy'))
rows = []
for name, dp, tp, op in nets:
    D = np.load(dp, allow_pickle=False) == 1; np.fill_diagonal(D, False); T = np.load(tp).astype(bool); np.fill_diagonal(T, False); S = np.load(op).T.astype(float); K = len(D); r = int(D.sum()); np.fill_diagonal(S, -np.inf)
    s = np.maximum(np.sort(S.ravel())[::-1][:K * (K - 1)], 1e-300); ks = np.arange(5, K * (K - 1) // 2 + 1); kh = int(ks[np.argmax(np.log(s[ks - 1] / s[ks]))])
    G = np.zeros(K * K, bool); G[np.argsort(-S.ravel())[:kh]] = True; G = G.reshape(K, K); f = lambda X: 2 * (X & D).sum() / (X.sum() + r)
    rows.append(dict(network=name, r=r, k_THP=int(T.sum()), k_hat=kh, THP_own=f(T), OTH_own=f(G), OTH_ge_THP=bool(f(G) >= f(T))))
R = pd.DataFrame(rows); R.to_csv('G16_results.csv', index=False); w = int(R.OTH_ge_THP.sum())
open('G16_GAP.md', 'w').write('# G16: OTH own-size graph by the largest-gap rule vs THP own graph\n\n' + R.round(3).to_markdown(index=False) + f"\n\nD4: OTH own-graph F1 >= THP on {w}/9 networks -> **{'complete estimator' if w >= 6 else 'ranking method'}**"); print(R.round(3).to_string(index=False))
