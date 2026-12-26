"""G29 (pre-registered 2026-12-23): lagged-correlation rule and pooled cumulants under the injected offsets of G28; lag measurement; finer constructed grid.
Usage: python3 G29_OTHERS.py <huawei root> <out prefix> [--thp]"""
import sys, numpy as np, pandas as pd
U, OUT, THP = sys.argv[1], sys.argv[2], '--thp' in sys.argv
_argv = sys.argv; sys.argv = [_argv[0], U, 'X', 'unused.csv', '--no-thp']
exec(open('G28_INJECT.py').read().split("rows = []")[0]); OUT = _argv[2]
from NPHC import cumulants, fit as nfit
name = '18V_55N_Wireless'; d, D, A, n_dev = load(name, 120.0, False); K = len(D); N = neighbourhoods(A, False); tau = tau_of(D); Dm = tau.max(); NT = int(D.sum())
def f1k(Sc):
    Sc = Sc.astype(float).copy(); np.fill_diagonal(Sc, 0.0); m = ~np.eye(K, dtype=bool); s, y = Sc[m], D[m]; pos = np.where(s > 0)[0]; sel = pos[np.argsort(-s[pos])][:NT]
    return 2 * int(y[sel].sum()) / (len(sel) + NT), float(np.mean([Sc[c, e] > Sc[e, c] for c, e in zip(*np.where(D))]))
def ptr(x):
    d2 = x.assign(w=(x.start_timestamp // 300).astype(int))
    F = d2.groupby(['device_id', 'w', 'alarm_id']).start_timestamp.min().unstack('alarm_id').reindex(columns=range(K)).values
    C = d2.groupby(['device_id', 'w', 'alarm_id']).size().unstack('alarm_id').reindex(columns=range(K)).fillna(0).values
    Cz = (C - C.mean(0)) / np.where(C.std(0) > 0, C.std(0), 1); corr = Cz.T @ Cz / len(C); Tm = np.zeros((K, K)); nb = np.zeros((K, K), int)
    for a in range(K):
        for b in range(K):
            if a == b: continue
            m = ~np.isnan(F[:, a]) & ~np.isnan(F[:, b]); nb[a, b] = m.sum()
            if m.sum(): Tm[a, b] = np.mean(np.where(F[m, a] < F[m, b], 1.0, np.where(F[m, a] == F[m, b], 0.5, 0.0)))
    G = (Tm > 0.5) & (corr > 0) & (nb > 0); np.fill_diagonal(G, False); return np.where(G, corr, 0.0)
def nphc(x):
    T = float(x.start_timestamp.max()) + 1.0; present = sorted(int(a) for a in x.alarm_id.unique()); seqs = [np.sort(x[x.alarm_id == a].start_timestamp.values.astype(float)) for a in present]
    Lam, Cc, Kc = cumulants(seqs, T, 300.0); Gp, f = nfit(Lam, Cc, Kc); Gm = np.zeros((K, K)); ix = np.array(present); Gm[np.ix_(ix, ix)] = Gp; return Gm
conds = [('none', 0, 0)] + [('constructed', B, 0) for B in (10, 15, 30, 60, 120, 600)] + [('random', B, s) for B in (30, 120, 600) for s in range(400, 405)]
rows = []; G0 = None; base = order_check(d, D, 600); test = [e for e, v in base.items() if v != 'not testable']
for kind, B, seed in conds:
    o = np.zeros(K) if kind == 'none' else (np.random.default_rng(seed).integers(-B, B + 1, K).astype(float) if kind == 'random' else np.round(B * (Dm - tau) / Dm).astype(float))
    x = shifted(d, o); r = dict(kind=kind, B=B, seed=seed); pf, pd_ = f1k(ptr(x)); Gm = nphc(x); nf, nd = f1k(np.clip(Gm.T, 0, None))
    if kind == 'none': G0 = Gm
    m = ~np.eye(K, dtype=bool); r.update(PTR_F1=pf, PTR_dir=pd_, NPHC_F1=nf, NPHC_dir=nd, NPHC_corr_base=float(np.corrcoef(Gm[m], G0[m])[0, 1]))
    if THP and kind == 'constructed' and B in (10, 15, 60):
        v = order_check(x, D, 600, test); T = float(x.start_timestamp.max()) + 1.0
        r.update(parent_first=sum(a == 'parent first' for a in v.values()), child_first=sum(a == 'child first' for a in v.values()))
        f1, da, oh = oth_scores(x, D, N, n_dev, T, 38, True); f0, d0, _ = oth_scores(x, D, N, n_dev, T, 38, False); r.update(OTH_F1=f1, OTHno_F1=f0)
        X = pd.DataFrame({'event': x.alarm_id.values, 'timestamp': x.start_timestamp.values.astype(float), 'node': x.device_id.values})
        mm = ttpm_class()(A.astype(float), delta=0.1, epsilon=1, max_hop=0, penalty='BIC', max_iter=300); mm.learn(X); G = np.asarray(mm.causal_matrix).astype(bool); np.fill_diagonal(G, False)
        tp = int((G & D).sum()); wrong = int((G.T & D & ~G).sum()); r.update(THP_F1=2 * tp / (int(G.sum()) + NT), THP_dir=tp / max(tp + wrong, 1))
    rows.append(r); print(r, flush=True); pd.DataFrame(rows).to_csv(OUT + '_results.csv', index=False)
# lag measurement on the unshifted log
x = d.sort_values(['start_timestamp', 'alarm_id', 'device_id'], kind='mergesort').reset_index(drop=True); x['ep'] = np.r_[0, np.cumsum(np.diff(x.start_timestamp.values) > 600)]
F = x.groupby(['ep', 'alarm_id']).start_timestamp.min().unstack().reindex(columns=range(K)).values; L = []
for (c, e), v in base.items():
    if v == 'parent first':
        b = ~np.isnan(F[:, c]) & ~np.isnan(F[:, e]); l = F[b, e] - F[b, c]; L += [dict(parent=c, child=e, lag=float(z)) for z in l]
L = pd.DataFrame(L); L.to_csv(OUT + '_lags.csv', index=False); a = L.lag.values
print('lags n', len(a), 'median', np.median(a), 'p90', np.percentile(a, 90), 'share |lag|<=30', float((np.abs(a) <= 30).mean()), 'share <0', float((a < 0).mean()), 'share ==0', float((a == 0).mean()), 'per-edge median range', L.groupby(['parent', 'child']).lag.median().min(), L.groupby(['parent', 'child']).lag.median().max())
