"""G8b (pre-registered): DAG-mismatch dose-response. Usage: python3 G8b_MISSPEC.py <huawei root>"""

import sys, time, numpy as np, pandas as pd
from OTH import fit, neighbourhoods
from sklearn.metrics import average_precision_score
U = sys.argv[1]
NETS = {'24V_439N_Microwave': (19.0, 79, 0.3519), '25V_474N_Microwave': (22.0, 70, 0.2661)}
def score(al, D, k):
    K = len(D); S = al.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]
    sel = np.zeros_like(y); sel[np.argsort(-s)[:k]] = True; tp = int((sel & y).sum()); return 2 * tp / (k + int(D.sum())), S
# ---------- G8 ----------
def simulate2(A, mu, alpha, T, offsets, rng, delay, burst=False):
    N = neighbourhoods(A, True); n, K = len(A), len(mu); out = []; gen = []
    if burst:
        nb = int(np.ceil(T / 3600)); mult = rng.lognormal(-1.5 ** 2 / 2, 1.5, nb)
        for b in range(nb):
            for v in range(n):
                for j in range(K):
                    gen += [(x, j, v) for x in rng.uniform(b * 3600, min((b + 1) * 3600, T), rng.poisson(mu[j] * mult[b] * min(3600, T - b * 3600)))]
    else:
        gen = [(x, j, v) for v in range(n) for j in range(K) for x in rng.uniform(0, T, rng.poisson(mu[j] * T))]
    while gen:
        new = []
        for t, j, v in gen:
            if t > T: continue
            out.append((t, j, v))
            for w in N[v]:
                for i in range(K):
                    for _ in range(rng.poisson(alpha[i, j])): new.append((t + delay(rng), i, w))
        gen = new
    E = np.array(out); return E[:, 0] + offsets[E[:, 1].astype(int)], E[:, 1].astype(int), E[:, 2].astype(int)
rows = []
for name, (Bhat, kT, thpF1) in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    A = np.load(f'{P}/Topology.npy') > 0; n = len(A); N = neighbourhoods(A, True); msz = np.mean([len(x) for x in N])
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); real3 = int(((d.start_timestamp - t0) / 86400 < 3).sum())
    for pp in (0.15, 0.30, 0.45):
      for rep in (False, True):
        cond = f'p{pp:.2f}' + ('+repeats' if rep else '')
        for seed in range(5):
            rng = np.random.default_rng(200 + seed); T = 3 * 86400.0; Dg = D.copy()
            if True:
                ed = list(zip(*np.where(D))); rng.shuffle(ed); m = int(pp * len(ed))
                for c, e in ed[:m]: Dg[c, e] = False; Dg[e, c] = True
                for c, e in ed[m:2 * m]:
                    Dg[c, e] = False
                    while True:
                        x, y = rng.integers(0, K, 2)
                        if x != y and not Dg[x, y] and not Dg[y, x]: Dg[x, y] = True; break
            outdeg = np.maximum(Dg.sum(1), 1); alpha = np.zeros((K, K))
            for c, e in zip(*np.where(Dg)): alpha[e, c] = 0.3 / (outdeg[c] * msz)
            amp = np.linalg.inv(np.eye(K) - alpha * msz).sum(0).mean()
            rep_f = 4.0 if rep else 1.0
            mu = np.full(K, real3 / (3 * 86400.0) / (n * K * amp * rep_f))
            off = rng.uniform(-Bhat, Bhat, K); off -= off.mean()
            delay = lambda r: r.exponential(40)
            t, a, u = simulate2(A, mu, alpha, T, off, rng, delay, burst=False)
            if rep:
                k = rng.poisson(3, len(t)); idx = np.repeat(np.arange(len(t)), k)
                t = np.r_[t, t[idx] + rng.uniform(0, 600, len(idx))]; a = np.r_[a, a[idx]]; u = np.r_[u, u[idx]]
            
            t = t - t.min(); keep = t <= T; t, a, u = t[keep], a[keep], u[keep]
            t1 = time.time(); al, o, f, npairs = fit(t, a, u, N, n, K, T, True)
            f1, S = score(al, D, NT)
            rows.append(dict(network=name, condition=cond, p=pp, repeats=rep, seed=seed, events=len(t), real_3day=real3, F1_at_kE=f1,
                             dir_acc_true=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])), secs=round(time.time() - t1)))
            print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('G8b_results.csv', index=False)
M = R.groupby(['network', 'p', 'repeats']).F1_at_kE.agg(['mean', 'std']).reset_index()
real = {'24V_439N_Microwave': (0.28, 0.35), '25V_474N_Microwave': (0.17, 0.27)}
M['reproduces_real_gap'] = [real[n][0] - 0.0 <= m <= real[n][1] + 0.0 for n, m in zip(M.network, M['mean'])]
lines = ["# G8b: DAG-mismatch dose-response, alone and with repeated alarms (pre-registered, descriptive)", "", M.round(3).to_markdown(index=False), ""]
for n in real:
    for rep in (False, True):
        hit = M[(M.network == n) & (M.repeats == rep) & M.reproduces_real_gap].p
        lines.append(f"- {n}, repeats={rep}: smallest p reproducing the real range: {hit.min() if len(hit) else 'none of 0.15/0.30/0.45'}")
open('G8b_MISSPEC.md', 'w').write('\n'.join(lines)); print('\n'.join(lines))
