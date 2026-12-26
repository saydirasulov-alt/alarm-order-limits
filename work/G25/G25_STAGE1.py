"""G25 stage 1 (pre-registered): TCCM skeleton + OTH orientation on the nine networks. Run from work/: python G25/G25_STAGE1.py <huawei root> <csl root>"""
import sys, os, glob, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'G24')); from TCCM import window_counts, tccm, f1
H_, C_ = sys.argv[1], sys.argv[2]
def hybrid(G, S):
    """G: TCCM graph [parent, child]; S[c, e]: OTH score of c -> e. Orient every skeleton pair by the larger score."""
    K = len(G); Sk = G | G.T; Hy = np.zeros((K, K), bool)
    for a in range(K):
        for b in range(a + 1, K):
            if Sk[a, b]: Hy[(a, b) if S[a, b] >= S[b, a] else (b, a)] = True
    return Hy
if __name__ == '__main__':
    nets = [('18V', f'{H_}/18V_55N_Wireless/18V_55N_Wireless', 120.0, 'thp_graph_18V_55N_Wireless_holdout_hop0_delta0.1.npy', 'G5_alpha_18V_55N_Wireless_off.npy'),
            ('24V', f'{H_}/24V_439N_Microwave/24V_439N_Microwave', 3.0, 'thp_graph_24V_439N_Microwave_holdout_hop1_delta0.1.npy', 'G5_alpha_24V_439N_Microwave_off.npy'),
            ('25V', f'{H_}/25V_474N_Microwave/25V_474N_Microwave', 3.0, 'thp_graph_25V_474N_Microwave_holdout_hop1_delta0.1.npy', 'G5_alpha_25V_474N_Microwave_off.npy')]
    S12 = pd.read_csv('G12_summary.csv'); TRD = {1: 3.5, 2: 3.5, 3: 3.5, 4: 13.5, 5: 3.5, 6: 15.5}
    for k in range(1, 7):
        b = int(S12[S12.ds == k].OTH_sel_binv.iloc[0]); nets.append((f'CSL{k}', f'{C_}/CSL_ds{k}/CSL_ds{k}', TRD[k], glob.glob(f'G12/server/thp_graph_CSL_ds{k}_holdout_hop*_delta0.1.npy')[0], f'G12/server/G12_OTH_alpha_ds{k}_b{b}_off.npy'))
    rows = []
    for name, P, trd, tp, op in nets:
        D = np.load(f'{P}/DAG.npy', allow_pickle=False) == 1; np.fill_diagonal(D, False); K = len(D); r = int(D.sum()); T_ = np.load(tp, allow_pickle=False).astype(bool); np.fill_diagonal(T_, False)
        d = pd.read_csv(f'{P}/Alarm.csv'); n = int(d.device_id.max()) + 1; t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < trd]; t = (d.start_timestamp - t0).values.astype(float)
        A = (np.load(f'{P}/Topology.npy', allow_pickle=False) > 0) if os.path.exists(f'{P}/Topology.npy') else None
        X, Z = window_counts(t, d.alarm_id.values.astype(int), d.device_id.values.astype(int), n, K, A, t.max() + 1); G, al, added = tccm(X, Z); S = np.load(op, allow_pickle=False).T.astype(float); Hy = hybrid(G, S)
        np.save(f'{HERE}/G25_tccm_{name}.npy', G); np.save(f'{HERE}/G25_hybrid_{name}.npy', Hy); Sk, Dk = G | G.T, D | D.T; tps = int((Sk & Dk).sum() / 2); k = int(Hy.sum())
        rows.append(dict(network=name, r=r, k_THP=int(T_.sum()), k=k, rel_err=abs(k - r) / r, THP_own=f1(T_, D), TCCM_own=f1(G, D), hybrid=f1(Hy, D), skeleton_precision=tps / max(k, 1), skeleton_recall=tps / r, hybrid_ge_THP=bool(f1(Hy, D) >= f1(T_, D)))); print(rows[-1], flush=True)
    R = pd.DataFrame(rows); R.to_csv(f'{HERE}/G25_stage1.csv', index=False); c = R[R.network.isin(['CSL1', 'CSL2', 'CSL3', 'CSL5'])]; a_, b_ = int(c.hybrid_ge_THP.sum()), int((c.rel_err <= 0.20).sum()); ok = a_ >= 3 and b_ >= 3
    md = '# G25 stage 1: TCCM skeleton + OTH orientation (development datasets)\n\n' + R.round(3).to_markdown(index=False) + f"\n\nGate 1a: hybrid >= THP own on {a_}/4 (need 3); Gate 1b: size within 20% on {b_}/4 (need 3) -> **{'PASS: go to stage 2' if ok else 'FAIL: stop'}**\n"
    open(f'{HERE}/G25_STAGE1.md', 'w').write(md); print(md)
