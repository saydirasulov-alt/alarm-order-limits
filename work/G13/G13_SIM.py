"""G13 (pre-registered): write the simulated logs of G8b/G8c (no repeated alarms) for p = 0 (generating graph = expert DAG) and p = 0.30,
seeds 0 and 1, both microwave networks, in the Huawei layout, so that THP, NPHC and SHP can be run on exactly the data OTH was scored on.
Generation is identical to G8b_MISSPEC.py (same rng seeds 200 + seed, same perturbation, rates, offsets, delays).
Usage: python G13_SIM.py <huawei root> <out dir>"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from OTH import neighbourhoods
U, OUT = sys.argv[1], sys.argv[2]
NETS = {'24V_439N_Microwave': 19.0, '25V_474N_Microwave': 22.0}
def simulate2(A, mu, alpha, T, offsets, rng, delay):
    N = neighbourhoods(A, True); n, K = len(A), len(mu); out = []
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
for name, Bhat in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy', allow_pickle=False).astype(bool); np.fill_diagonal(D, False); K = len(D)
    A = np.load(f'{P}/Topology.npy', allow_pickle=False) > 0; n = len(A); N = neighbourhoods(A, True); msz = np.mean([len(x) for x in N])
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); real3 = int(((d.start_timestamp - t0) / 86400 < 3).sum())
    for pp in (0.0, 0.30):
        for seed in (0, 1):
            rng = np.random.default_rng(200 + seed); T = 3 * 86400.0; Dg = D.copy()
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
            mu = np.full(K, real3 / (3 * 86400.0) / (n * K * amp))
            off = rng.uniform(-Bhat, Bhat, K); off -= off.mean()
            t, a, u = simulate2(A, mu, alpha, T, off, rng, lambda r: r.exponential(40))
            t = t - t.min(); keep = t <= T; t, a, u = t[keep], a[keep], u[keep]
            tag = f'SIM_{name[:3]}_p{int(round(pp * 100)):02d}_s{seed}'; Q = f'{OUT}/{tag}/{tag}'; os.makedirs(Q, exist_ok=True)
            o = np.argsort(t); pd.DataFrame({'alarm_id': a[o], 'device_id': u[o], 'start_timestamp': np.round(t[o], 3)}).to_csv(f'{Q}/Alarm.csv', index=False)
            np.save(f'{Q}/DAG.npy', D.astype(int)); np.save(f'{Q}/DAG_gen.npy', Dg.astype(int)); np.save(f'{Q}/Topology.npy', A.astype(int))
            json.dump(dict(network=name, p=pp, seed=seed, events=int(len(t)), T=T), open(f'{Q}/meta.json', 'w'))
            print(tag, len(t), flush=True)
