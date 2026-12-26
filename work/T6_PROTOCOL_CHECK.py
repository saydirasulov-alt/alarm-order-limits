"""Does T6's 85% come from real RCA ability or from the evaluation protocol? (Huawei 18V, expert DAG)
Checks: (1) episode selection with vs without the time-order condition; (2) how concentrated the true root types are;
(3) an episode-independent global type ranking; (4) per-root-type breakdown.
Usage: python3 T6_PROTOCOL_CHECK.py <Alarm.csv> <DAG.npy>"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]).sort_values('start_timestamp', kind='stable').reset_index(drop=True)
G = np.load(sys.argv[2]).astype(bool); K = len(G); A = G.copy()
for k in range(K): A |= A[:, [k]] & A[[k], :]
t = d.start_timestamp.values; d['ep'] = np.r_[0, np.cumsum(np.diff(t) > 600)]; day = (t - t.min()) / 86400
tr, te = d[day < 120], d[day >= 120]
ORD = np.zeros((K, K))
for _, g in tr.groupby('ep'):
    S = list(g.drop_duplicates('alarm_id').alarm_id)
    for i in range(len(S)):
        for j in range(i + 1, len(S)): ORD[S[i], S[j]] += 1
glob = (ORD - ORD.T).sum(1)                                   # episode-independent ranking of types
rows = []
for _, g in te.groupby('ep'):
    first = g.drop_duplicates('alarm_id'); S = list(first.alarm_id); fs = dict(zip(first.alarm_id, first.start_timestamp))
    if len(S) < 2: continue
    has_edge = any(G[a, b] for a in S for b in S if a != b)
    ordered = any(G[a, b] and fs[a] <= fs[b] for a in S for b in S if a != b)
    roots = {a for a in S if not any(A[b, a] for b in S if b != a) and any(A[a, c] for c in S if c != a)}
    if not has_edge or not roots: continue
    t6 = max(S, key=lambda a: (sum(ORD[a, b] - ORD[b, a] for b in S if b != a), -S.index(a)))
    rows.append(dict(ordered=ordered, k=len(S), nroots=len(roots), root_types=tuple(sorted(roots)),
                     earliest=S[0] in roots, T6=t6 in roots, glob=max(S, key=lambda a: (glob[a], -S.index(a))) in roots,
                     chance=len(roots) / len(S), t6_pick=t6))
R = pd.DataFrame(rows)
def show(sub, name):
    print(f"{name:55s} n={len(sub):5d}  earliest {sub.earliest.mean():.3f}  T6 {sub.T6.mean():.3f}  global-rank {sub.glob.mean():.3f}  random {sub.chance.mean():.3f}")
print("Root = alarm type with no DAG ancestor present in the episode and >=1 descendant present (DAG only; no names, no order).")
show(R[R.ordered], "(a) current protocol: cause starts before effect")
show(R, "(b) any episode with a DAG edge, order NOT required")
show(R[~R.ordered], "(c) only episodes where order is reversed/absent")
show(R[R.nroots == 1], "(d) episodes with exactly one true root")
show(R[R.k >= 4], "(e) episodes with >= 4 alarm types")
vc = pd.Series([r for rs in R.root_types for r in rs]).value_counts(normalize=True)
print(f"\nDistinct root types: {vc.size}; share of the most common root type: {vc.iloc[0]:.2f}; top-3 share: {vc.iloc[:3].sum():.2f}")
print("T6's most frequent picks:", R.t6_pick.value_counts(normalize=True).head(5).round(2).to_dict())
print("Global type ranking (top 5 by net precedence in training):", list(np.argsort(-glob)[:5]))
R.drop(columns='root_types').to_csv('T6_PROTOCOL_CHECK_episodes.csv', index=False)
