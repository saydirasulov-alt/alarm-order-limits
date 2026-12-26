"""G23 (pre-registered): moment-guided graph-size selection (MGS) for OTH. Stage 1 on the nine networks of G16. Run from work/: python G23/G23_MGS.py <huawei root> <csl root>"""
import sys, glob, numpy as np, pandas as pd
H_, C_ = sys.argv[1], sys.argv[2]; HW = 600.0
def mgs(S, t, a, u, n, K, A, T):
    """S[c, e] = score of c->e. Returns k_hat and the BIC path."""
    W = int(T // HW); keep = t < W * HW; w = (t[keep] // HW).astype(int); X = np.zeros((W, n, K), np.float32); np.add.at(X, (w, u[keep], a[keep]), 1.0)
    Z = X if A is None else np.einsum('uv,wvk->wuk', (A | np.eye(n, dtype=bool)).astype(np.float32), X)
    Xc = (X - X.mean(0)).reshape(-1, K).astype(float); Zc = (Z - Z.mean(0)).reshape(-1, K).astype(float); N = len(Xc)
    Szz = Zc.T @ Zc; Szx = Zc.T @ Xc; Sxx = (Xc ** 2).sum(0); live = Sxx > 0
    s = S.astype(float).copy(); np.fill_diagonal(s, -np.inf); order = np.argsort(-s.ravel())[:K * (K - 1) // 2]
    par = [[] for _ in range(K)]; rss = Sxx.copy(); path = []
    for k, f in enumerate(order, 1):
        c, e = divmod(int(f), K); par[e].append(c)
        if live[e]:
            P = par[e]; b = np.linalg.solve(Szz[np.ix_(P, P)] + 1e-8 * np.trace(Szz) / K * np.eye(len(P)), Szx[P, e]); rss[e] = max(Sxx[e] - Szx[P, e] @ b, 1e-12 * Sxx[e])
        path.append(N * np.log(rss[live] / N).sum() + k * np.log(N))
    return int(np.argmin(path)) + 1, np.array(path), order
def load(P, trd):
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < trd]; t = (d.start_timestamp - t0).values.astype(float)
    return t, d.alarm_id.values.astype(int), d.device_id.values.astype(int), int(pd.read_csv(f'{P}/Alarm.csv').device_id.max()) + 1, t.max() + 1
if __name__ == '__main__':
    nets = [('18V', f'{H_}/18V_55N_Wireless/18V_55N_Wireless', 120.0, 'thp_graph_18V_55N_Wireless_holdout_hop0_delta0.1.npy', 'G5_alpha_18V_55N_Wireless_off.npy'),
            ('24V', f'{H_}/24V_439N_Microwave/24V_439N_Microwave', 3.0, 'thp_graph_24V_439N_Microwave_holdout_hop1_delta0.1.npy', 'G5_alpha_24V_439N_Microwave_off.npy'),
            ('25V', f'{H_}/25V_474N_Microwave/25V_474N_Microwave', 3.0, 'thp_graph_25V_474N_Microwave_holdout_hop1_delta0.1.npy', 'G5_alpha_25V_474N_Microwave_off.npy')]
    S12 = pd.read_csv('G12_summary.csv'); TRD = {1: 3.5, 2: 3.5, 3: 3.5, 4: 13.5, 5: 3.5, 6: 15.5}
    for k in range(1, 7):
        b = int(S12[S12.ds == k].OTH_sel_binv.iloc[0]); nets.append((f'CSL{k}', f'{C_}/CSL_ds{k}/CSL_ds{k}', TRD[k], glob.glob(f'G12/server/thp_graph_CSL_ds{k}_holdout_hop*_delta0.1.npy')[0], f'G12/server/G12_OTH_alpha_ds{k}_b{b}_off.npy'))
    import os; rows = []
    for name, P, trd, tp, op in nets:
        D = np.load(f'{P}/DAG.npy', allow_pickle=False) == 1; np.fill_diagonal(D, False); K = len(D); r = int(D.sum()); T_ = np.load(tp, allow_pickle=False).astype(bool); np.fill_diagonal(T_, False)
        t, a, u, n, T = load(P, trd); A = (np.load(f'{P}/Topology.npy', allow_pickle=False) > 0) if os.path.exists(f'{P}/Topology.npy') else None
        S = np.load(op, allow_pickle=False).T; kh, path, order = mgs(S, t, a, u, n, K, A, T); G = np.zeros(K * K, bool); G[order[:kh]] = True; G = G.reshape(K, K); f = lambda X: 2 * (X & D).sum() / (X.sum() + r)
        rows.append(dict(network=name, r=r, k_THP=int(T_.sum()), k_hat=kh, rel_err=abs(kh - r) / r, THP_own=f(T_), OTH_MGS=f(G), OTH_ge_THP=bool(f(G) >= f(T_)))); print(rows[-1], flush=True)
    R = pd.DataFrame(rows); R.to_csv('G23/G23_stage1.csv', index=False); c = R[R.network.isin(['CSL1', 'CSL2', 'CSL3', 'CSL5'])]
    a_, b_, c_ = int((c.rel_err <= 0.10).sum()), int(R.OTH_ge_THP.sum()), bool((c.k_hat >= 0.5 * c.r).all()); ok = a_ >= 3 and b_ >= 6 and c_
    open('G23/G23_STAGE1.md', 'w').write('# G23 stage 1: moment-guided size selection (development networks)\n\n' + R.round(3).to_markdown(index=False) + f"\n\nD12a: within 10% on {a_}/4 (need 3); D12b: OTH own >= THP own on {b_}/9 (need 6); D12c: no collapse: {c_} -> **{'PASS: go to the frozen test' if ok else 'FAIL: stop'}**\n"); print(open('G23/G23_STAGE1.md').read())
