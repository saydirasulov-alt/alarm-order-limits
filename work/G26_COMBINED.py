"""G26 (pre-registered 2026-12-22 in A2_PROTOCOL.md): combined artefacts and more seeds for the OTH simulations.
Usage: python3 G26_COMBINED.py <huawei root> [--seeds 300-309] [--out G26_results.csv]"""
import sys, time, argparse, numpy as np, pandas as pd
from OTH import fit, neighbourhoods
ap = argparse.ArgumentParser(); ap.add_argument('U'); ap.add_argument('--seeds', default='300-309'); ap.add_argument('--out', default='G26_results.csv')
ap.add_argument('--parts', default='ABC'); ap.add_argument('--nets', default='24V_439N_Microwave,25V_474N_Microwave'); a = ap.parse_args()
s0, s1 = map(int, a.seeds.split('-')); SEEDS = range(s0, s1 + 1)
NETS = {'24V_439N_Microwave': (19.0, 79, 0.3519), '25V_474N_Microwave': (22.0, 70, 0.2661)}
def score(al, D, k):
    K = len(D); S = al.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]
    sel = np.zeros_like(y); sel[np.argsort(-s)[:k]] = True; tp = int((sel & y).sum()); return 2 * tp / (k + int(D.sum())), S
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
def perturb(D, p, rng):
    K = len(D); Dg = D.copy(); ed = list(zip(*np.where(D))); rng.shuffle(ed); m = int(p * len(ed))
    for c, e in ed[:m]: Dg[c, e] = False; Dg[e, c] = True
    for c, e in ed[m:2 * m]:
        Dg[c, e] = False
        while True:
            x, y = rng.integers(0, K, 2)
            if x != y and not Dg[x, y] and not Dg[y, x]: Dg[x, y] = True; break
    return Dg
CONFIGS = []
if 'A' in a.parts: CONFIGS += [('A_base', 0, False), ('A_all4', 0, True)]
if 'B' in a.parts: CONFIGS += [('B_all4_p30', 0.30, True)]
if 'C' in a.parts: CONFIGS += [('C_p15', 0.15, False), ('C_p30', 0.30, False), ('C_p45', 0.45, False)]
rows = []
for name in a.nets.split(','):
    Bhat, kT, thpF1 = NETS[name]
    P = f'{a.U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    A = np.load(f'{P}/Topology.npy') > 0; n = len(A); N = neighbourhoods(A, True); msz = np.mean([len(x) for x in N])
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); real3 = int(((d.start_timestamp - t0) / 86400 < 3).sum())
    for cond, p, art in CONFIGS:
        for seed in SEEDS:
            rng = np.random.default_rng(1000 * (1 + sorted(NETS).index(name)) + seed); T = 3 * 86400.0
            Dg = perturb(D, p, rng) if p > 0 else D.copy()
            outdeg = np.maximum(Dg.sum(1), 1); alpha = np.zeros((K, K))
            for c, e in zip(*np.where(Dg)): alpha[e, c] = 0.3 / (outdeg[c] * msz)
            amp = np.linalg.inv(np.eye(K) - alpha * msz).sum(0).mean(); rep_f = 4.0 if art else 1.0
            mu = np.full(K, real3 / (3 * 86400.0) / (n * K * amp * rep_f))
            off = rng.uniform(-Bhat, Bhat, K); off -= off.mean()
            delay = (lambda r: r.lognormal(np.log(40), 1.5)) if art else (lambda r: r.exponential(40))
            t, al_, u = simulate2(A, mu, alpha, T, off, rng, delay, burst=art)
            if art:
                k = rng.poisson(3, len(t)); idx = np.repeat(np.arange(len(t)), k)
                t = np.r_[t, t[idx] + rng.uniform(0, 600, len(idx))]; al_ = np.r_[al_, al_[idx]]; u = np.r_[u, u[idx]]
                t = np.floor(t)
            t = t - t.min(); keep = t <= T; t, al_, u = t[keep], al_[keep], u[keep]
            t1 = time.time(); est, o, f, npairs = fit(t, al_, u, N, n, K, T, True)
            f1, S = score(est, D, NT); f1g, _ = score(est, Dg, int(Dg.sum())); ov = float((D & Dg).sum() / NT)
            rows.append(dict(network=name, config=cond, seed=seed, events=len(t), real_3day=real3, F1_vs_expert=f1, F1_vs_generating=f1g, overlap=ov,
                             dir_acc_true=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(Dg))])), secs=round(time.time() - t1)))
            print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(a.out, index=False)
