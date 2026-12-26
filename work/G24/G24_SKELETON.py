"""Descriptive follow-up to G24 stage A (after the gate): skeleton accuracy of the TCCM graphs on the same six simulated logs."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from TCCM import window_counts, tccm, simulate
U = sys.argv[1]; rows = []
for name, BH in (('24V_439N_Microwave', 19.0), ('25V_474N_Microwave', 22.0)):
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy', allow_pickle=False) == 1; np.fill_diagonal(D, False); K = len(D); r = int(D.sum()); A = np.load(f'{P}/Topology.npy', allow_pickle=False) > 0; n = len(A)
    msz = np.mean((A | np.eye(n, dtype=bool)).sum(1)); d = pd.read_csv(f'{P}/Alarm.csv'); rate = int(((d.start_timestamp - d.start_timestamp.min()) / 86400 < 3).sum()) / (3 * 86400.0)
    for seed in (0, 1, 2):
        rng = np.random.default_rng(2100 + seed); T = 3 * 86400.0; outdeg = np.maximum(D.sum(1), 1); alpha = np.zeros((K, K))
        for c, e in zip(*np.where(D)): alpha[e, c] = 0.3 / (outdeg[c] * msz)
        amp = np.linalg.inv(np.eye(K) - alpha * msz).sum(0).mean(); mu = np.full(K, rate / (n * K * amp)); off = rng.uniform(-BH, BH, K); off -= off.mean()
        t, a, u = simulate(A, mu, alpha, T, off, rng); X, Z = window_counts(t, a, u, n, K, A, T); G, al, added = tccm(X, Z); Sk, Dk = G | G.T, D | D.T; tp = int((Sk & Dk).sum() / 2); k = int(G.sum())
        rows.append(dict(network=name[:3], seed=seed, r=r, k=k, skeleton_precision=tp / k, skeleton_recall=tp / r, skeleton_F1=2 * tp / (k + r), correctly_oriented_share=float((G & D).sum() / max(tp, 1))))
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'G24_skeleton.csv'), index=False)
