"""G15 (pre-registered): dispersion-ordering estimator (DO). No event order is used, only window counts.
Usage: python G15_DO.py sim <sim dir> | csl | huawei <huawei root>"""
import sys, os, glob, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'G12'))
def do_fit(t, a, u, K, Abar, T, H):
    """Abar: (n, n) bool, neighbourhood incl. self. Returns score[c, e] (edge c->e), order, ratios along the order."""
    n = len(Abar); W = int(T // H); keep = t < W * H; w = (t[keep] // H).astype(int)
    X = np.zeros((W, n, K)); np.add.at(X, (w, u[keep], a[keep]), 1.0)
    Z = np.einsum('uv,wvk->wuk', Abar.astype(float), X)
    M = X.sum((0, 1)); Xc = (X - X.mean(0)).reshape(-1, K); Zc = (Z - Z.mean(0)).reshape(-1, K)
    Szz = Zc.T @ Zc; Szx = Zc.T @ Xc; Sxx = (Xc ** 2).sum(0)
    def rss(i, A):
        if not A: return Sxx[i]
        b = np.linalg.solve(Szz[np.ix_(A, A)] + 1e-8 * np.eye(len(A)), Szx[A, i]); return Sxx[i] - Szx[A, i] @ b
    rem = [i for i in range(K) if M[i] > 0]; A = []; ratios = []
    while rem:
        r = [rss(i, A) / M[i] for i in rem]; j = int(np.argmin(r)); ratios.append(float(r[j])); A.append(rem.pop(j))
    S = np.zeros((K, K))
    for p, i in enumerate(A):
        if p == 0: continue
        P = A[:p]; b = np.linalg.solve(Szz[np.ix_(P, P)] + 1e-8 * np.eye(p), Szx[P, i])
        S[P, i] = np.clip(b * np.sqrt(np.diag(Szz)[P] / max(Sxx[i], 1e-12)), 0, None)
    return S, A + [i for i in range(K) if M[i] == 0], ratios
def topk(S, k):
    K = len(S); s = S.astype(float).copy(); np.fill_diagonal(s, 0); idx = np.argsort(-s.ravel())[:k]; idx = idx[s.ravel()[idx] > 0]; G = np.zeros(K * K, bool); G[idx] = True; return G.reshape(K, K)
def f1(G, X): return 2 * (G & X).sum() / max(G.sum() + X.sum(), 1)
def nb(A): return A | np.eye(len(A), dtype=bool)
mode = sys.argv[1]; rows = []
if mode == 'sim':
    for Q in sorted(glob.glob(f'{sys.argv[2]}/SIM_*/SIM_*')):
        d = pd.read_csv(f'{Q}/Alarm.csv'); D = np.load(f'{Q}/DAG.npy').astype(bool); Dg = np.load(f'{Q}/DAG_gen.npy').astype(bool); A = np.load(f'{Q}/Topology.npy') > 0; meta = json.load(open(f'{Q}/meta.json'))
        for H in (600.0, 300.0, 1800.0):
            S, order, ratios = do_fit(d.start_timestamp.values.astype(float), d.alarm_id.values, d.device_id.values, len(D), nb(A), 3 * 86400.0, H); r = int(Dg.sum()); G = topk(S, r)
            pos = {v: i for i, v in enumerate(order)}; rows.append(dict(dataset=os.path.basename(Q), network=meta['network'][:3], p=meta['p'], seed=meta['seed'], H=H, F1_vs_Dg=f1(G, Dg), F1_vs_D=f1(G, D),
                             order_acc=float(np.mean([pos[c] < pos[e] for c, e in zip(*np.where(Dg))])), first_ratio=ratios[0], median_ratio=float(np.median(ratios))))
            print(rows[-1], flush=True)
    R = pd.DataFrame(rows); R.to_csv(f'{HERE}/G15_sim.csv', index=False); P = R[R.H == 600]; g = P[P.p == 0].groupby('network').F1_vs_Dg.mean()
    md = ["# G15 gate: DO on the simulated logs of G13", "", R.groupby(['network', 'p', 'H'])[['F1_vs_Dg', 'F1_vs_D', 'order_acc', 'first_ratio', 'median_ratio']].mean().round(3).reset_index().to_markdown(index=False), "",
          f"Gate (H = 600 s, p = 0, mean F1 vs generating graph >= 0.8 on both networks): {g.round(3).to_dict()} -> **{'PASS' if (g >= 0.8).all() else 'FAIL'}**"]
    open(f'{HERE}/G15_GATE.md', 'w').write('\n'.join(md)); print('\n'.join(md))
elif mode == 'csl':
    from G12_common import load
    for k in range(1, 7):
        D, d, P = load(k); K = len(D); full = pd.read_csv(f'{P}/Alarm.csv', usecols=['device_id']); n = int(full.device_id.max()) + 1
        A = (np.load(f'{P}/Topology.npy') > 0) if os.path.exists(f'{P}/Topology.npy') else np.zeros((n, n), bool); aud = pd.read_csv(f'{HERE}/../G12/G12_audit_ds{k}.csv'); rev = aud[aud.status == 'reversed'][['cause', 'effect']].values
        for H in (600.0, 300.0, 1800.0):
            S, order, ratios = do_fit(d.t.values, d.alarm_id.values, d.device_id.values, K, nb(A), float(d.t.max()) + 1, H); r = int(D.sum()); np.save(f'{HERE}/G15_score_ds{k}_H{int(H)}.npy', S)
            rows.append(dict(dataset=k, H=H, r=r, F1_at_r=f1(topk(S, r), D), n_rev=len(rev), dir_acc_rev=float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else np.nan, first_ratio=ratios[0], median_ratio=float(np.median(ratios))))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{HERE}/G15_csl.csv', index=False)
elif mode == 'huawei':
    os.chdir(os.path.join(HERE, '..')); from G10_common import NETS, load, reversed_edges
    for name in NETS:
        D, d = load(sys.argv[2], name); K = len(D); P = f'{sys.argv[2]}/{name}/{name}'; n = int(pd.read_csv(f'{P}/Alarm.csv', usecols=['device_id']).device_id.max()) + 1
        A = (np.load(f'{P}/Topology.npy') > 0) if os.path.exists(f'{P}/Topology.npy') else np.zeros((n, n), bool); rev = reversed_edges(name); kT = NETS[name][1]
        for H in (600.0, 300.0, 1800.0):
            S, order, ratios = do_fit(d.t.values, d.alarm_id.values, d.device_id.values, K, nb(A), float(d.t.max()) + 1, H); r = int(D.sum()); np.save(f'{HERE}/G15_score_{name}_H{int(H)}.npy', S)
            rows.append(dict(network=name, H=H, THP_F1=NETS[name][2], F1_at_kTHP=f1(topk(S, kT), D), F1_at_r=f1(topk(S, r), D), n_rev=len(rev),
                             dir_acc_rev=float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else np.nan, first_ratio=ratios[0], median_ratio=float(np.median(ratios))))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{HERE}/G15_huawei.csv', index=False)
