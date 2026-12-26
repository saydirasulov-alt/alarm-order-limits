"""G24 stage A (pre-registered): TCCM on model-matched simulated logs (generator of G21). Run from work/: python G24/G24_STAGE_A.py <huawei root>"""
import sys, os, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from TCCM import window_counts, tccm, f1, simulate
U = sys.argv[1]; rows = []
for name, BH in (('24V_439N_Microwave', 19.0), ('25V_474N_Microwave', 22.0)):
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy', allow_pickle=False) == 1; np.fill_diagonal(D, False); K = len(D); r = int(D.sum()); A = np.load(f'{P}/Topology.npy', allow_pickle=False) > 0; n = len(A)
    msz = np.mean((A | np.eye(n, dtype=bool)).sum(1)); d = pd.read_csv(f'{P}/Alarm.csv'); rate = int(((d.start_timestamp - d.start_timestamp.min()) / 86400 < 3).sum()) / (3 * 86400.0)
    for seed in (0, 1, 2):
        rng = np.random.default_rng(2100 + seed); T = 3 * 86400.0; outdeg = np.maximum(D.sum(1), 1); alpha = np.zeros((K, K))
        for c, e in zip(*np.where(D)): alpha[e, c] = 0.3 / (outdeg[c] * msz)
        amp = np.linalg.inv(np.eye(K) - alpha * msz).sum(0).mean(); mu = np.full(K, rate / (n * K * amp)); off = rng.uniform(-BH, BH, K); off -= off.mean()
        t, a, u = simulate(A, mu, alpha, T, off, rng); t1 = time.time(); X, Z = window_counts(t, a, u, n, K, A, T); G, al, added = tccm(X, Z)
        rows.append(dict(network=name[:3], seed=seed, events=int(len(t)), r=r, k=int(G.sum()), rel_err=abs(int(G.sum()) - r) / r, F1_vs_Dg=f1(G, D), precision=float((G & D).sum() / max(G.sum(), 1)), recall=float((G & D).sum() / r),
                         reversed=int((G & D.T).sum()), secs=round(time.time() - t1))); print(json.dumps(rows[-1]), flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'G24_stageA.csv'), index=False); M = R.groupby('network')[['F1_vs_Dg', 'rel_err', 'precision', 'recall', 'k']].mean()
ok = bool((M.F1_vs_Dg >= 0.80).all() and (M.rel_err <= 0.20).all())
md = '# G24 stage A: TCCM on model-matched simulated logs\n\n' + R.round(3).to_markdown(index=False) + '\n\n' + M.round(3).to_markdown() + f"\n\nGate A (mean F1 >= 0.80 and mean size error <= 0.20 on both networks): **{'PASS' if ok else 'FAIL'}**\n"
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'G24_STAGE_A.md'), 'w').write(md); print(md)
