"""G5s + G8 (pre-registered). Usage: python3 G8_MISSPEC.py <huawei root>"""
import sys, time, numpy as np, pandas as pd
from OTH import fit, neighbourhoods
from sklearn.metrics import average_precision_score
U = sys.argv[1]
NETS = {'24V_439N_Microwave': (19.0, 79, 0.3519), '25V_474N_Microwave': (22.0, 70, 0.2661)}
def score(al, D, k):
    K = len(D); S = al.T.copy(); np.fill_diagonal(S, -np.inf); mask = ~np.eye(K, dtype=bool); y = D[mask]; s = S[mask]
    sel = np.zeros_like(y); sel[np.argsort(-s)[:k]] = True; tp = int((sel & y).sum()); return 2 * tp / (k + int(D.sum())), S
# ---------- G5s ----------
s_rows = []
for name, (Bhat, kT, thpF1) in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D)
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < 3.0]
    n_dev = int(pd.read_csv(f'{P}/Alarm.csv', usecols=['device_id']).device_id.max()) + 1
    A = np.load(f'{P}/Topology.npy') > 0; N = neighbourhoods(A, True); T = float(d.start_timestamp.max() - t0) + 1.0
    for lab, ex, win in (('exact_comp', True, 600.0), ('win900', False, 900.0), ('both', True, 900.0)):
        t1 = time.time(); al, o, f, npairs = fit((d.start_timestamp - t0).values.astype(float), d.alarm_id.values, d.device_id.values, N, n_dev, K, T, True, exact_comp=ex, win=win)
        f1, _ = score(al, D, kT); s_rows.append(dict(network=name, variant=lab, F1_at_kTHP=f1, THP_F1=thpF1, below_THP=f1 < thpF1, secs=round(time.time() - t1)))
        print(s_rows[-1], flush=True)
S5 = pd.DataFrame(s_rows); S5.to_csv('G5s_results.csv', index=False)
open('G5s.md', 'w').write('\n'.join(["# G5s: OTH sensitivity (exact compensator, 900 s window)", "", S5.round(3).to_markdown(index=False), "",
    f"G5 conclusion holds (every variant below THP): **{bool(S5.below_THP.all())}** (G5 reference: 24V 0.278, 25V 0.174)"]))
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
    for cond in ('base', 'wrongDAG', 'bursty', 'kernel', 'res1s', 'repeats'):
        for seed in (0, 1, 2):
            rng = np.random.default_rng(100 + seed); T = 3 * 86400.0; Dg = D.copy()
            if cond == 'wrongDAG':
                ed = list(zip(*np.where(D))); rng.shuffle(ed); m = int(0.3 * len(ed))
                for c, e in ed[:m]: Dg[c, e] = False; Dg[e, c] = True
                for c, e in ed[m:2 * m]:
                    Dg[c, e] = False
                    while True:
                        x, y = rng.integers(0, K, 2)
                        if x != y and not Dg[x, y] and not Dg[y, x]: Dg[x, y] = True; break
            outdeg = np.maximum(Dg.sum(1), 1); alpha = np.zeros((K, K))
            for c, e in zip(*np.where(Dg)): alpha[e, c] = 0.3 / (outdeg[c] * msz)
            amp = np.linalg.inv(np.eye(K) - alpha * msz).sum(0).mean()
            rep_f = 4.0 if cond == 'repeats' else 1.0
            mu = np.full(K, real3 / (3 * 86400.0) / (n * K * amp * rep_f))
            off = rng.uniform(-Bhat, Bhat, K); off -= off.mean()
            delay = (lambda r: r.lognormal(np.log(40), 1.5)) if cond == 'kernel' else (lambda r: r.exponential(40))
            t, a, u = simulate2(A, mu, alpha, T, off, rng, delay, burst=(cond == 'bursty'))
            if cond == 'repeats':
                k = rng.poisson(3, len(t)); idx = np.repeat(np.arange(len(t)), k)
                t = np.r_[t, t[idx] + rng.uniform(0, 600, len(idx))]; a = np.r_[a, a[idx]]; u = np.r_[u, u[idx]]
            if cond == 'res1s': t = np.floor(t)
            t = t - t.min(); keep = t <= T; t, a, u = t[keep], a[keep], u[keep]
            t1 = time.time(); al, o, f, npairs = fit(t, a, u, N, n, K, T, True)
            f1, S = score(al, D, NT)
            rows.append(dict(network=name, condition=cond, seed=seed, events=len(t), real_3day=real3, F1_at_kE=f1,
                             dir_acc_true=float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])), secs=round(time.time() - t1)))
            print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('G8_results.csv', index=False)
M = R.groupby(['condition', 'network']).F1_at_kE.mean().unstack()
expl = [c for c in M.index if (M.loc[c] <= 0.40).all()]; notsuff = [c for c in M.index if (M.loc[c] >= 0.80).all()]
open('G8_MISSPEC.md', 'w').write('\n'.join(["# G8: misspecification probes (descriptive, pre-registered)", "", R.round(3).to_markdown(index=False), "",
    "Mean F1 at k=|E|:", "", M.round(3).to_markdown(), "", f"Can explain the gap alone (mean F1 <= 0.40 on both): **{expl or 'none'}**",
    f"Not sufficient alone (mean F1 >= 0.80 on both): {notsuff}"]))
print(M)
