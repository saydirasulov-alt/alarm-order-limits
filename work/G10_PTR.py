"""G10 (pre-registered): order-and-co-occurrence rule reimplemented from the text of Huawei patent CN109905270B.
The patent's formulas (1)-(3) are images; this follows the textual description (see A2_PROTOCOL.md). Usage: python3 G10_PTR.py <huawei root>"""
import sys, numpy as np, pandas as pd
from G10_common import NETS, load, evaluate
U = sys.argv[1]; WIN = 300.0; rows = []
for name in NETS:
    D, d = load(U, name); K = len(D)
    d['w'] = (d.t // WIN).astype(int)
    first = d.groupby(['device_id', 'w', 'alarm_id']).t.min().unstack('alarm_id').reindex(columns=range(K))        # first time per cell
    cnt = d.groupby(['device_id', 'w', 'alarm_id']).size().unstack('alarm_id').reindex(columns=range(K)).fillna(0)
    F = first.values; C = cnt.values
    T = np.full((K, K), 0.5); Wt = np.zeros((K, K)); nboth = np.zeros((K, K), int)
    Cz = (C - C.mean(0)) / np.where(C.std(0) > 0, C.std(0), 1)
    corr = (Cz.T @ Cz) / len(C)
    for a in range(K):
        for b in range(K):
            if a == b: continue
            m = ~np.isnan(F[:, a]) & ~np.isnan(F[:, b]); nboth[a, b] = m.sum()
            if m.sum() == 0: T[a, b] = 0.0; continue
            T[a, b] = np.mean(np.where(F[m, a] < F[m, b], 1.0, np.where(F[m, a] == F[m, b], 0.5, 0.0)))
    Wt = corr
    G = (T > 0.5) & (Wt > 0) & (nboth > 0); np.fill_diagonal(G, False)
    S = np.where(G, Wt, 0.0)
    r = evaluate(S, D, name, graph=G); r['method'] = 'PTR (patent rule)'; rows.append(r); print(r, flush=True)
R = pd.DataFrame(rows); R.to_csv('G10_PTR_results.csv', index=False)
open('G10_PTR.md', 'w').write("# G10: patent-rule baseline (CN109905270B, text-based reimplementation)\n\n" + R.round(4).to_markdown(index=False))
