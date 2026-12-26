"""Scale check for Theorem 1 (added in the revision; descriptive, no estimator involved).
For each Huawei network: longest-path depth D and largest edge gap L of the expert DAG, and the smallest ratio
rho* = optimum of the linear programme h_e-h_c >= 1 on F, h_e-h_c <= rho on E\\F (h = minus the offset). It equals the largest
ratio (edges of F) / (kept edges) on a directed cycle of the graph with F reversed. Reading (corrected 2026-12-25): per-type offsets
can make exactly F child-first only if some kept edge has a delay of at least rho* times that of some edge of F. It is NOT a bound on
(smallest kept delay) / (largest delay on F), which can be 1. Every expert edge outside F is kept here, including edges without a
reliable order and untestable ones (a completion); SCALE_CHECK_SUPPORTED.py keeps only the significantly parent-first edges and finds no cycle. Computed by linear programming. Reversed sets: all edges with verdict 'child first' (binomial, uncorrected), and those that
also pass the conditional randomisation test with BH control ('beyond_counts_bh').
Usage: python3 SCALE_CHECK.py <huawei root> <occ_examples dir>"""
import sys, numpy as np, pandas as pd
from scipy.optimize import linprog
U, O = sys.argv[1], sys.argv[2]
NETS = {'18V': '18V_55N_Wireless', '24V': '24V_439N_Microwave', '25V': '25V_474N_Microwave'}
def depth(D):
    K = len(D); tau = np.zeros(K, int)
    for _ in range(K):
        for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
    return tau
for k, name in NETS.items():
    D = np.load(f'{U}/{name}/{name}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D)
    tau = depth(D); ed = list(zip(*np.where(D))); L = max(tau[e] - tau[c] for c, e in ed)
    o = pd.read_csv(f'{O}/occ_{k}_order.csv'); rev = o[o.verdict.str.startswith('child first')]
    rbh = o[(o.verdict.str.startswith('child first')) & (o.beyond_counts_bh == True)]
    out = [f'{k}: K={K} edges={len(ed)} depth D={tau.max()} max edge gap L={L}']
    for lab, sel in (('reversed (binomial)', rev), ('reversed, beyond counts (BH)', rbh)):
        F = {(int(p), int(c)) for p, c in zip(sel.parent, sel.child)}
        Fe = [x for x in ed if x in F]; Ke = [x for x in ed if x not in F]
        # variables h_0..h_{K-1}, rho ; minimise rho
        A = []; b = []
        for c, e in Fe: r = np.zeros(K + 1); r[c] = 1; r[e] = -1; A.append(r); b.append(-1)       # h_e - h_c >= 1
        for c, e in Ke: r = np.zeros(K + 1); r[e] = 1; r[c] = -1; r[K] = -1; A.append(r); b.append(0)  # h_e - h_c <= rho
        cost = np.zeros(K + 1); cost[K] = 1
        res = linprog(cost, A_ub=np.array(A), b_ub=np.array(b), bounds=[(None, None)] * K + [(0, None)], method='highs')
        h = res.x[:K]; out.append(f'   {lab}: |F|={len(Fe)}, rho*={res.x[K]:.3f}, offset shift range={h.max()-h.min():.2f} (units of the largest delay on F)')
    print('\n'.join(out))
