"""Exploratory follow-up to G25 (after its gate): are the hybrid graphs acyclic, and does a DAG-constrained orientation change F1?
Pairs are processed in decreasing order of |score(a->b) - score(b->a)|; the preferred direction is kept unless it closes a directed cycle, in which case the other direction is used (or the pair is dropped if both close a cycle)."""
import sys, os, glob, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); H_, C_ = sys.argv[1], sys.argv[2]
def cyclic(G):
    K = len(G); R = G.copy()
    for k in range(K): R |= np.outer(R[:, k], R[k, :])
    return bool(np.diag(R).any())
def dag_orient(Sk, S):
    K = len(Sk); pairs = sorted([(abs(S[a, b] - S[b, a]), a, b) for a in range(K) for b in range(a + 1, K) if Sk[a, b]], reverse=True); G = np.zeros((K, K), bool); reach = np.eye(K, dtype=bool)
    for _, a, b in pairs:
        p, c = (a, b) if S[a, b] >= S[b, a] else (b, a)
        for x, y in ((p, c), (c, p)):
            if not reach[y, x]: G[x, y] = True; reach |= np.outer(reach[:, x], reach[y, :]); break
    return G
f1 = lambda G, D: 2 * int((G & D).sum()) / max(int(G.sum()) + int(D.sum()), 1)
S12 = pd.read_csv('G12_summary.csv'); rows = []
src = [('18V', f'{H_}/18V_55N_Wireless/18V_55N_Wireless', 'G5_alpha_18V_55N_Wireless_off.npy'), ('24V', f'{H_}/24V_439N_Microwave/24V_439N_Microwave', 'G5_alpha_24V_439N_Microwave_off.npy'), ('25V', f'{H_}/25V_474N_Microwave/25V_474N_Microwave', 'G5_alpha_25V_474N_Microwave_off.npy')]
src += [(f'CSL{k}', f'{C_}/CSL_ds{k}/CSL_ds{k}', f'G12/server/G12_OTH_alpha_ds{k}_b{int(S12[S12.ds == k].OTH_sel_binv.iloc[0])}_off.npy') for k in range(1, 7)]
for name, P, op in src:
    D = np.load(f'{P}/DAG.npy', allow_pickle=False) == 1; np.fill_diagonal(D, False); Hy = np.load(f'{HERE}/G25_hybrid_{name}.npy'); T = np.load(f'{HERE}/G25_tccm_{name}.npy'); S = np.load(op, allow_pickle=False).T.astype(float); Gd = dag_orient(T | T.T, S)
    rows.append(dict(network=name, hybrid_cyclic=cyclic(Hy), reference_cyclic=cyclic(D), hybrid_F1=f1(Hy, D), dag_constrained_edges=int(Gd.sum()), dag_constrained_cyclic=cyclic(Gd), dag_constrained_F1=f1(Gd, D)))
R = pd.DataFrame(rows); R.to_csv(f'{HERE}/G25_dag_check.csv', index=False); print(R.round(3).to_string(index=False))
