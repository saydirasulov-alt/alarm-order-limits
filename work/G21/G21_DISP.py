"""G21 (pre-registered): sample complexity of the dispersion-ordering estimator (simulation only). Resumable. Usage: python G21_DISP.py <huawei root> <network name>"""
import sys, os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); U, name = sys.argv[1], sys.argv[2]; BH = {'24V_439N_Microwave': 19.0, '25V_474N_Microwave': 22.0}[name]
out = os.path.join(HERE, f'G21_{name[:3]}.jsonl'); done = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy', allow_pickle=False).astype(bool); np.fill_diagonal(D, False); K = len(D); r = int(D.sum())
A = np.load(f'{P}/Topology.npy', allow_pickle=False) > 0; n = len(A); Abar = A | np.eye(n, dtype=bool); nbr = [np.where(Abar[v])[0] for v in range(n)]; msz = np.mean([len(x) for x in nbr])
ptr = np.concatenate([[0], np.cumsum([len(x) for x in nbr])]); flat = np.concatenate(nbr)
d = pd.read_csv(f'{P}/Alarm.csv'); rate = int(((d.start_timestamp - d.start_timestamp.min()) / 86400 < 3).sum()) / (3 * 86400.0)
def simulate(mu, alpha, T, off, rng):
    cnt = rng.poisson(mu[None, :] * T, (n, K)); v, j = np.nonzero(cnt); v = np.repeat(v, cnt[v, j]); j = np.repeat(j, cnt[cnt > 0]); t = rng.uniform(0, T, len(v)); ts, js, vs = [], [], []
    while len(t):
        ok = t <= T; t, j, v = t[ok], j[ok], v[ok]; ts.append(t); js.append(j); vs.append(v); nt, nj, nv = [], [], []
        for a in range(0, len(t), 100000):
            tt, jj, vv = t[a:a + 100000], j[a:a + 100000], v[a:a + 100000]; deg = ptr[vv + 1] - ptr[vv]; src = np.repeat(np.arange(len(tt)), deg)
            w = flat[np.concatenate([np.arange(ptr[x], ptr[x + 1]) for x in vv])] if len(vv) else np.zeros(0, int)
            c = rng.poisson(alpha[:, jj[src]].T); pi, ki = np.nonzero(c); rep = c[pi, ki]; pi = np.repeat(pi, rep); ki = np.repeat(ki, rep)
            nt.append(tt[src[pi]] + rng.exponential(40, len(pi))); nj.append(ki); nv.append(w[pi])
        t, j, v = np.concatenate(nt), np.concatenate(nj), np.concatenate(nv)
    t, j, v = np.concatenate(ts), np.concatenate(js), np.concatenate(vs); return t + off[j], j, v
def do_fit(t, a, u, T, H):
    W = int(T // H); keep = (t >= 0) & (t < W * H); w = (t[keep] // H).astype(int); X = np.zeros((W, n, K), np.float32); np.add.at(X, (w, u[keep], a[keep]), 1.0)
    Z = np.einsum('uv,wvk->wuk', Abar.astype(np.float32), X); M = X.sum((0, 1)).astype(float); Xc = (X - X.mean(0)).reshape(-1, K).astype(float); Zc = (Z - Z.mean(0)).reshape(-1, K).astype(float)
    Szz = Zc.T @ Zc; Szx = Zc.T @ Xc; Sxx = (Xc ** 2).sum(0)
    def rss(i, B):
        if not B: return Sxx[i]
        b = np.linalg.solve(Szz[np.ix_(B, B)] + 1e-8 * np.eye(len(B)), Szx[B, i]); return Sxx[i] - Szx[B, i] @ b
    rem = [i for i in range(K) if M[i] > 0]; B = []; ratios = []
    while rem:
        q = [rss(i, B) / M[i] for i in rem]; x = int(np.argmin(q)); ratios.append(float(q[x])); B.append(rem.pop(x))
    S = np.zeros((K, K))
    for p, i in enumerate(B):
        if p == 0: continue
        Pp = B[:p]; b = np.linalg.solve(Szz[np.ix_(Pp, Pp)] + 1e-8 * np.eye(p), Szx[Pp, i]); S[Pp, i] = np.clip(b * np.sqrt(np.diag(Szz)[Pp] / max(Sxx[i], 1e-12)), 0, None)
    return S, B + [i for i in range(K) if M[i] == 0], Sxx / np.maximum(M, 1)
CONDS = [(3, 0.3), (12, 0.3), (24, 0.3), (3, 0.6), (3, 0.9)]
if len(sys.argv) > 3: CONDS = [(float(sys.argv[3]), 0.3)]          # smoke test
for days, s in CONDS:
    for seed in (0, 1, 2):
        if any(x['days'] == days and x['strength'] == s and x['seed'] == seed for x in done): continue
        rng = np.random.default_rng(2100 + seed); T = days * 86400.0; outdeg = np.maximum(D.sum(1), 1); alpha = np.zeros((K, K))
        for c, e in zip(*np.where(D)): alpha[e, c] = s / (outdeg[c] * msz)
        amp = np.linalg.inv(np.eye(K) - alpha * msz).sum(0).mean(); mu = np.full(K, rate / (n * K * amp)); off = rng.uniform(-BH, BH, K); off -= off.mean()
        t, a, u = simulate(mu, alpha, T, off, rng); S, order, disp = do_fit(t, a, u, T, 600.0)
        s2 = S.copy(); np.fill_diagonal(s2, 0); idx = np.argsort(-s2.ravel())[:r]; idx = idx[s2.ravel()[idx] > 0]; G = np.zeros(K * K, bool); G[idx] = True; G = G.reshape(K, K)
        pos = {x: i for i, x in enumerate(order)}; roots = D.sum(0) == 0
        x = dict(network=name[:3], days=days, strength=s, seed=seed, events=int(len(t)), F1_vs_Dg=2 * int((G & D).sum()) / max(int(G.sum()) + r, 1), order_acc=float(np.mean([pos[c] < pos[e] for c, e in zip(*np.where(D))])),
                 disp_roots=float(np.median(disp[roots])) if roots.any() else None, disp_nonroots=float(np.median(disp[~roots])))
        done.append(x); open(out, 'a').write(json.dumps(x) + '\n'); print(json.dumps(x), flush=True)
print('DONE', name, flush=True)
