"""Second scale check for Remark 4 (added 2026-12-25 after an independent audit; descriptive, not pre-specified).
SCALE_CHECK.py keeps EVERY expert edge outside F in the expert order (a completion). Here only the edges with a significant
parent-first verdict (P) are kept and the edges without a reliable order or without enough co-occurrences are left free.
Output: whether the graph (P kept, F reversed) is acyclic and the optimum of the same linear programme (0 = no bound).
Usage: python3 SCALE_CHECK_SUPPORTED.py <occ_examples dir>"""
import sys, numpy as np, pandas as pd, networkx as nx
from scipy.optimize import linprog
out = ['| network | verdicts | parent-first kept | child-first reversed | acyclic | rho* |', '|---|---|---|---|---|---|']
for k in ('24V', '25V'):
    o = pd.read_csv(f'{sys.argv[1]}/occ_{k}_order.csv'); K = int(max(o.parent.max(), o.child.max())) + 1
    pf, cf = o.verdict.str.startswith('parent first'), o.verdict.str.startswith('child first')
    for lab, a, b in (('binomial', pf, cf), ('binomial and conditional test with BH', pf & (o.beyond_counts_bh == True), cf & (o.beyond_counts_bh == True))):
        Fe = list(zip(o[b].parent, o[b].child)); Ke = list(zip(o[a].parent, o[a].child))
        G = nx.DiGraph(); G.add_edges_from(Ke); G.add_edges_from([(e, c) for c, e in Fe]); A = []; rhs = []
        for c, e in Fe: r = np.zeros(K + 1); r[c] = 1; r[e] = -1; A.append(r); rhs.append(-1)
        for c, e in Ke: r = np.zeros(K + 1); r[e] = 1; r[c] = -1; r[K] = -1; A.append(r); rhs.append(0)
        cost = np.zeros(K + 1); cost[K] = 1; res = linprog(cost, A_ub=np.array(A), b_ub=np.array(rhs), bounds=[(None, None)] * K + [(0, None)], method='highs')
        out.append(f'| {k} | {lab} | {len(Ke)} | {len(Fe)} | {nx.is_directed_acyclic_graph(G)} | {res.x[K]:.1f} |')
open('SCALE_CHECK_SUPPORTED.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
