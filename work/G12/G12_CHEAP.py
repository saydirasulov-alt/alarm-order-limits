"""G12 (pre-registered): order audit, PTR and pooled NPHC (H = 300 s) on the six CSL datasets, fitting half."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '..'); from NPHC import cumulants, fit
from G12_common import load, order_audit, evaluate
rows, aud = [], []
for k in range(1, 7):
    D, d, P = load(k); K = len(D); A = order_audit(D, d); A.insert(0, 'dataset', k); aud.append(A); A.to_csv(f'G12_audit_ds{k}.csv', index=False)
    # PTR
    d2 = d.assign(w=(d.t // 300).astype(int))
    F = d2.groupby(['device_id', 'w', 'alarm_id']).t.min().unstack('alarm_id').reindex(columns=range(K)).values
    C = d2.groupby(['device_id', 'w', 'alarm_id']).size().unstack('alarm_id').reindex(columns=range(K)).fillna(0).values
    Cz = (C - C.mean(0)) / np.where(C.std(0) > 0, C.std(0), 1); corr = Cz.T @ Cz / len(C); Tm = np.zeros((K, K)); nb = np.zeros((K, K), int)
    for a in range(K):
        for b in range(K):
            if a == b: continue
            m = ~np.isnan(F[:, a]) & ~np.isnan(F[:, b]); nb[a, b] = m.sum()
            if m.sum(): Tm[a, b] = np.mean(np.where(F[m, a] < F[m, b], 1.0, np.where(F[m, a] == F[m, b], 0.5, 0.0)))
    G = (Tm > 0.5) & (corr > 0) & (nb > 0); np.fill_diagonal(G, False)
    r = evaluate(np.where(G, corr, 0.0), D, A, graph=G); r.update(dataset=k, method='PTR'); rows.append(r); print(r, flush=True)
    # NPHC pooled
    T = float(d.t.max()) + 1.0; present = sorted(int(a) for a in d.alarm_id.unique())
    seqs = [np.sort(d[d.alarm_id == a].t.values) for a in present]
    Lam, Cc, Kc = cumulants(seqs, T, 300.0); Gp, f = fit(Lam, Cc, Kc)
    Gm = np.zeros((K, K)); ix = np.array(present); Gm[np.ix_(ix, ix)] = Gp; np.save(f'G12_NPHC_ds{k}.npy', Gm)
    r = evaluate(np.clip(Gm.T, 0, None), D, A); r.update(dataset=k, method='NPHC'); rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv('G12_cheap_results.csv', index=False); pd.concat(aud).to_csv('G12_audit_all.csv', index=False)
