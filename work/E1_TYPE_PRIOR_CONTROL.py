"""E1 - type-prior control. Why does a global alarm-type prior reach ~96%, and does episode-specific information add anything?
Fixes requested by the independent audit (2026-10-16):
  * ties: alarms with the same timestamp are TIED; tied first appearances are never counted as precedence, and
    'earliest alarm' scores 1/m when m types share the earliest timestamp (expected value of a random tie-break);
  * deterministic tie-breaking for argmax rules: by alarm_id (documented);
  * the SAME episode population is used for every method within a setting;
  * strict past: training statistics use only days < train_days.
Reports: overall, root-type macro (balanced) accuracy, excluding the dominant root type, rare-root types, timestamp jitter.
Usage: python3 E1_TYPE_PRIOR_CONTROL.py <Alarm.csv> <DAG.npy> <Topology.npy|none> <train_days> <gap_s> [thp_graph.npy|none]"""
import sys, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
csv, dagp, topp, TRD, GAP = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
Lp = sys.argv[6] if len(sys.argv) > 6 else 'none'
raw = pd.read_csv(csv); G = np.load(dagp).astype(bool); K = len(G)
A = G.copy()
for k in range(K): A |= A[:, [k]] & A[[k], :]
AL = None
if Lp != 'none':
    AL = np.load(Lp).astype(bool)
    for k in range(K): AL |= AL[:, [k]] & AL[[k], :]
comp = connected_components(csr_matrix(np.load(topp)), directed=False)[1] if topp != 'none' else None
def run(jitter, seed=0):
    d = raw.copy()
    if jitter > 0:
        d['start_timestamp'] = d.start_timestamp + np.random.default_rng(seed).uniform(-jitter, jitter, len(d))
    d = d.sort_values(['start_timestamp', 'alarm_id'], kind='mergesort').reset_index(drop=True)
    d['grp'] = comp[d.device_id.values] if comp is not None else 0
    d['day'] = (d.start_timestamp - raw.start_timestamp.min()) / 86400
    def episodes(df):
        for _, gg in df.groupby('grp'):
            e = np.r_[0, np.cumsum(np.diff(gg.start_timestamp.values) > GAP)]
            for _, g in gg.groupby(e): yield g
    def first_times(g): return g.groupby('alarm_id').start_timestamp.min().to_dict()
    ORD = np.zeros((K, K))
    for g in episodes(d[d.day < TRD]):
        fs = first_times(g); S = list(fs)
        for a in S:
            for b in S:
                if a != b and fs[a] < fs[b]: ORD[a, b] += 1          # strict: ties are not counted
    NET = ORD - ORD.T; glob = NET.sum(1)
    freq = d[d.day < TRD].alarm_id.value_counts().reindex(range(K), fill_value=0).values
    rows = []
    for g in episodes(d[d.day >= TRD]):
        fs = first_times(g); S = sorted(fs, key=lambda a: (fs[a], a))
        if len(S) < 2 or not any(G[a, b] for a in S for b in S if a != b): continue   # population: >=2 types and >=1 expert edge (no order condition)
        roots = {a for a in S if not any(A[b, a] for b in S if b != a) and any(A[a, c] for c in S if c != a)}
        if not roots: continue
        t0 = fs[S[0]]; tied = [a for a in S if fs[a] == t0]
        pick = lambda key: max(S, key=lambda a: (key(a), -a))       # deterministic tie-break: smaller alarm_id wins
        r = {'root_types': tuple(sorted(roots)), 'chance': len(roots) / len(S), 'k': len(S),
             'earliest (tie-aware)': sum(a in roots for a in tied) / len(tied),
             'T6 episode precedence': pick(lambda a: sum(NET[a, b] for b in S if b != a)) in roots,
             'global type prior': pick(lambda a: glob[a]) in roots,
             'most frequent type (history)': pick(lambda a: freq[a]) in roots}
        if AL is not None:
            C = [a for a in S if not any(AL[b, a] for b in S if b != a)] or S
            r['THP graph root, then earliest'] = min(C, key=lambda a: (fs[a], a)) in roots
        rows.append(r)
    return pd.DataFrame(rows)
R = run(0)
M = [c for c in R.columns if c not in ('root_types', 'chance', 'k')]
dom = pd.Series([x for rs in R.root_types for x in rs]).value_counts()
top = dom.index[0]
R['primary_root'] = [min(rs, key=lambda x: (-dom[x], x)) for rs in R.root_types]
rare = set(dom.index[dom / dom.sum() < 0.05])
def tab(sub):
    return {m: sub[m].mean() for m in M} | {'random': sub.chance.mean(), 'n': len(sub)}
out = {'overall': tab(R),
       'root-type macro (balanced)': {**{m: R.groupby('primary_root')[m].mean().mean() for m in M}, 'random': R.groupby('primary_root').chance.mean().mean(), 'n': R.primary_root.nunique()},
       f'excluding dominant root type {top}': tab(R[[top not in rs for rs in R.root_types]]),
       'rare root types (<5% each)': tab(R[[bool(set(rs) & rare) and not (set(rs) - rare) for rs in R.root_types]])}
for j in (1, 5, 30):
    J = run(j, seed=1); out[f'timestamp jitter +-{j}s'] = tab(J)
T = pd.DataFrame(out).T
name = csv.split('/')[-2]
print(f"{name}: gap {GAP}s, train days < {TRD}; population = test episodes with >=2 types and >=1 expert edge")
print(f"dominant root type {top}: {dom.iloc[0]/dom.sum():.2f} of root labels; {len(dom)} root types; rare types {sorted(rare)}")
pd.set_option('display.width', 250); print(T.round(3).to_string())
T.to_csv(f"E1_{name}_gap{GAP}.csv")
