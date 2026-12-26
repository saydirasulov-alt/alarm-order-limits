"""G30, cheap part (see the compute amendment in A2_PROTOCOL.md): order audit, lagged-correlation rule and logged lags on CSL 1, 2, 3, 5 under injected offsets.
Usage: python3 G30_CHEAP.py <out.csv>"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '..'); from G12_common import load, order_audit, evaluate
CONDS = [('none', 0, 0), ('constructed', 30, 0), ('constructed', 120, 0), ('random', 30, 400), ('random', 30, 401)]; rows = []
def ptr(d, K):
    d2 = d.assign(w=(d.t // 300).astype(int))
    F = d2.groupby(['device_id', 'w', 'alarm_id']).t.min().unstack('alarm_id').reindex(columns=range(K)).values
    C = d2.groupby(['device_id', 'w', 'alarm_id']).size().unstack('alarm_id').reindex(columns=range(K)).fillna(0).values
    Cz = (C - C.mean(0)) / np.where(C.std(0) > 0, C.std(0), 1); corr = Cz.T @ Cz / len(C); Tm = np.zeros((K, K)); nb = np.zeros((K, K), int)
    for a in range(K):
        for b in range(K):
            if a == b: continue
            m = ~np.isnan(F[:, a]) & ~np.isnan(F[:, b]); nb[a, b] = m.sum()
            if m.sum(): Tm[a, b] = np.mean(np.where(F[m, a] < F[m, b], 1.0, np.where(F[m, a] == F[m, b], 0.5, 0.0)))
    G = (Tm > 0.5) & (corr > 0) & (nb > 0); np.fill_diagonal(G, False); return np.where(G, corr, 0.0), G
for k in (1, 2, 3, 5):
    D, d0, P = load(k); K = len(D); tau = np.zeros(K, int)
    for _ in range(K):
        for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
    for kind, B, seed in CONDS:
        o = np.zeros(K) if kind == 'none' else (np.random.default_rng(seed).integers(-B, B + 1, K).astype(float) if kind == 'random' else np.round(B * (tau.max() - tau) / tau.max()).astype(float))
        d = d0.assign(t=d0.t + o[d0.alarm_id.values]); d = d.assign(t=d.t - d.t.min()); A = order_audit(D, d); S, G = ptr(d, K); e = evaluate(S, D, A, graph=G)
        r = dict(dataset=k, kind=kind, B=B, seed=seed, depth=int(tau.max()), forward=int((A.status == 'forward').sum()), reversed=int((A.status == 'reversed').sum()), ns=int((A.status == 'ns').sum()), PTR_F1=e['F1_at_k'], PTR_own_F1=e['own_F1'])
        if kind == 'none':  # lags on forward edges: first occurrence per device and 300 s window, as the rule sees them
            d2 = d.assign(w=(d.t // 300).astype(int)); F = d2.groupby(['device_id', 'w', 'alarm_id']).t.min().unstack('alarm_id').reindex(columns=range(K)).values; L = []
            for c, ef in A[A.status == 'forward'][['cause', 'effect']].values:
                m = ~np.isnan(F[:, c]) & ~np.isnan(F[:, ef]); L.append(F[m, ef] - F[m, c])
            L = np.concatenate(L); r.update(lag_n=len(L), lag_median=float(np.median(L)), lag_p90=float(np.percentile(L, 90)), lag_share_within30=float((np.abs(L) <= 30).mean()))
        rows.append(r); print(r, flush=True); pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
