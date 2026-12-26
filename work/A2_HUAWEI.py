"""A2 root-cause evaluation on Huawei alarm data (pre-registered in A2_PROTOCOL.md, 2026-10-16).
Tools learn only from the training period. Truth = expert DAG (never used by any method).
Usage: python3 A2_HUAWEI.py <Alarm.csv> <DAG.npy> <Topology.npy|none> <train_days> <gap_s> <thp_graph.npy> <block: week|day>"""
import sys, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
csv, dagp, topp, trd, GAP, Lp, BLOCK = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7]
d = pd.read_csv(csv).sort_values('start_timestamp', kind='stable').reset_index(drop=True)
G = np.load(dagp).astype(bool); K = len(G); L = np.load(Lp).astype(bool)
def closure(M):
    A = M.copy()
    for k in range(K): A |= A[:, [k]] & A[[k], :]
    return A
AG, AL = closure(G), closure(L)
if topp != 'none':
    _, comp = connected_components(csr_matrix(np.load(topp)), directed=False); d['grp'] = comp[d.device_id.values]
else:
    d['grp'] = 0
d['day'] = (d.start_timestamp - d.start_timestamp.min()) / 86400
def episodes(df):
    for _, gg in df.groupby('grp'):
        ep = np.r_[0, np.cumsum(np.diff(gg.start_timestamp.values) > GAP)]
        for _, g in gg.groupby(ep): yield g
# ---- T6: directional history prior from TRAINING episodes only ----
ORD = np.zeros((K, K))
for g in episodes(d[d.day < trd]):
    S = list(g.drop_duplicates('alarm_id').alarm_id)
    for i in range(len(S)):
        for j in range(i + 1, len(S)): ORD[S[i], S[j]] += 1
def t6_score(a, S): return sum(ORD[a, b] - ORD[b, a] for b in S if b != a)
def t7_cands(S): return [a for a in S if not any(AL[b, a] for b in S if b != a)] or list(S)
rows = []
for g in episodes(d[d.day >= trd]):
    first = g.drop_duplicates('alarm_id'); S = list(first.alarm_id); fs = dict(zip(first.alarm_id, first.start_timestamp))
    if len(S) < 2 or not any(G[a, b] and fs[a] <= fs[b] for a in S for b in S if a != b): continue
    roots = {a for a in S if not any(AG[b, a] for b in S if b != a) and any(AG[a, c] for c in S if c != a)}
    if not roots: continue
    C = t7_cands(S)
    pick = {
        'earliest alarm (0 calls)': (S[0], 0),
        'most devices (0 calls)': (g.groupby('alarm_id').device_id.nunique().idxmax(), 0),
        'T6 only (1 call)': (max(S, key=lambda a: (t6_score(a, S), -S.index(a))), 1),
        'T7 only (1 call)': (C[0], 1),
        'Fixed T7>T6 (2 calls)': (max(C, key=lambda a: (t6_score(a, S), -S.index(a))), 2),
    }
    # A2 adaptive (pre-registered): call T7; if its first candidate is the earliest alarm, stop; otherwise call T6 among T7 candidates
    pick['A2 adaptive'] = (C[0], 1) if C[0] == S[0] else (max(C, key=lambda a: (t6_score(a, S), -S.index(a))), 2)
    r = {'block': int(g.day.iloc[0] // (7 if BLOCK == 'week' else 1)), 'chance': len(roots) / len(S)}
    for k, (a, c) in pick.items(): r[k] = int(a in roots); r[k + '#calls'] = c
    rows.append(r)
R = pd.DataFrame(rows); M = [c for c in R.columns if c not in ('block', 'chance') and not c.endswith('#calls')]
name = csv.split('/')[-2]
tp = (L & G).sum(); print(f"{name}: THP graph {L.sum()} edges, precision {tp/max(L.sum(),1):.2f}, recall {tp/G.sum():.2f} | test cascade episodes {len(R)}, {R.block.nunique()} {BLOCK} blocks")
out = pd.DataFrame({'root_accuracy': [R[m].mean() for m in M], 'mean_calls': [R[m + '#calls'].mean() for m in M]}, index=M)
out.loc['random pick (expected)'] = [R.chance.mean(), 0]
print(out.round(3).to_string())
rng = np.random.default_rng(0); B = R.block.unique()
def ci(a, b):
    x = R[a] - R[b]; bs = []
    for _ in range(2000):
        idx = np.concatenate([np.where(R.block.values == w)[0] for w in rng.choice(B, len(B), replace=True)])
        bs.append(x.values[idx].mean())
    return x.mean(), *np.percentile(bs, [2.5, 97.5])
print("Pre-registered comparisons (point [95% block CI]):")
for a, b in [('T7 only (1 call)', 'earliest alarm (0 calls)'), ('A2 adaptive', 'earliest alarm (0 calls)'), ('A2 adaptive', 'Fixed T7>T6 (2 calls)')]:
    p, lo, hi = ci(a, b); print(f"  {a} - {b}: {p:+.3f} [{lo:+.3f}; {hi:+.3f}]")
out.to_csv(f"A2_HUAWEI_{name}.csv")
