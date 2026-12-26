"""X40 / G40: timestamp resolution against the offset term (generator offsets on or off, OTH with or without offsets). Same generator as G38.
Usage: python3 X40_RESOLUTION.py <huawei root> --nets 25V_474N_Microwave --seeds 600-602 --res 1,5,10,20,30,60,120 --out part.csv"""
import time, argparse, numpy as np, pandas as pd
from OTH import fit, neighbourhoods
ALL = ['base'] + [f'{a}:{l}' for a, ls in (('bursty', (0.75, 1.5, 2.25)), ('kernel', (0.75, 1.5, 2.25)), ('res', (1, 10, 60)), ('repeats', (1, 3, 6))) for l in ls]
ap = argparse.ArgumentParser(); ap.add_argument('U'); ap.add_argument('--seeds', default='600-602'); ap.add_argument('--out', default='X40_results_new.csv')
ap.add_argument('--nets', default='24V_439N_Microwave,25V_474N_Microwave'); ap.add_argument('--res', default='1,5,10,20,30,60,120'); ap.add_argument('--gen', default='1,0'); a = ap.parse_args(); a.conds = ','.join(f'res:{x}:{g}' for x in a.res.split(',') for g in a.gen.split(','))
import os; assert not os.path.exists(a.out), f'{a.out} exists; choose another --out (the script never overwrites a result file)'
s0, s1 = map(int, a.seeds.split('-')); NETS = {'24V_439N_Microwave': 19.0, '25V_474N_Microwave': 22.0}
def score(al, D, k):
    K = len(D); S = al.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]
    sel = np.zeros_like(y); sel[np.argsort(-s)[:k]] = True; tp = int((sel & y).sum()); return 2 * tp / (k + int(D.sum())), S
def simulate(N, n, mu, alpha, T, offsets, rng, delay, bsig):
    K = len(mu); out = []; gen = []
    if bsig > 0:
        nb = int(np.ceil(T / 3600)); mult = rng.lognormal(-bsig ** 2 / 2, bsig, nb)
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
for name in a.nets.split(','):
    Bhat = NETS[name]; P = f'{a.U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    A = np.load(f'{P}/Topology.npy') > 0; n = len(A); N = neighbourhoods(A, True); msz = np.mean([len(x) for x in N])
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); real3 = int(((d.start_timestamp - t0) / 86400 < 3).sum())
    outdeg = np.maximum(D.sum(1), 1); alpha = np.zeros((K, K))
    for c, e in zip(*np.where(D)): alpha[e, c] = 0.3 / (outdeg[c] * msz)
    amp = np.linalg.inv(np.eye(K) - alpha * msz).sum(0).mean()
    for cond in a.conds.split(','):
        art, lev, goff = cond.split(':'); lev = float(lev); goff = int(goff)
        for seed in range(s0, s1 + 1):
            rng = np.random.default_rng(1000 * (1 + sorted(NETS).index(name)) + seed); T = 3 * 86400.0
            rep_f = 1.0 + lev if art == 'repeats' else 1.0; mu = np.full(K, real3 / T / (n * K * amp * rep_f))
            off = rng.uniform(-Bhat, Bhat, K); off -= off.mean()
            if not goff: off = np.zeros(K)
            delay = (lambda r: r.lognormal(np.log(40), lev)) if art == 'kernel' else (lambda r: r.exponential(40))
            t, al_, u = simulate(N, n, mu, alpha, T, off, rng, delay, lev if art == 'bursty' else 0.0)
            if art == 'repeats':
                k = rng.poisson(lev, len(t)); idx = np.repeat(np.arange(len(t)), k)
                t = np.r_[t, t[idx] + rng.uniform(0, 600, len(idx))]; al_ = np.r_[al_, al_[idx]]; u = np.r_[u, u[idx]]
            if art == 'res': t = np.floor(t / lev) * lev
            t = t - t.min(); keep = t <= T; t, al_, u = t[keep], al_[keep], u[keep]
            for use in (True, False):
                t1 = time.time(); est, o, f, npairs = fit(t, al_, u, N, n, K, T, use); f1, S = score(est, D, NT)
                rows.append(dict(network=name, res=lev, gen_offsets=goff, oth_offsets=int(use), seed=seed, events=len(t), F1=f1,
                                 dir_acc=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])), ties=float(np.mean(np.diff(np.sort(t)) == 0)), secs=round(time.time() - t1)))
                print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(a.out, index=False)
