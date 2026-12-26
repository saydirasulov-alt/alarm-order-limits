"""E1 canonical evaluation (v2, 2026-10-16). Supersedes T6_PROTOCOL_CHECK.py and the root-cause parts of A2_HUAWEI.py,
which counted same-timestamp alarms by file row order.

Protocol:
- Episodes: same topology component (if given) and gaps <= GAP s. Built ONCE from the original timestamps, then frozen.
- Test population: test-period episodes with >=2 alarm types, >=1 expert edge among them and a non-empty structural root set.
  Frozen and saved as E1_manifest_<name>.csv.
- Structural root label: Y = f_G(S) = {a in S : no DAG ancestor of a in S, and >=1 DAG descendant of a in S}.
  It depends only on the type set S, not on order, devices or timing.
- Ties: same-timestamp first appearances are tied, never counted as precedence; "earliest" scores tied picks by expected value.
- Deterministic argmax tie-break: smaller alarm_id wins.
- Metrics for single-pick methods:
    any-root accuracy (pick in Y), single-root accuracy (|Y| = 1 only), root-level macro recall (mean over root types r of
    P(pick = r | r in Y)), primary-root macro accuracy (the earlier "balanced" metric, renamed), and multi-label recall
    (mean of |{pick} & Y| / |Y|).
- Order-only perturbation: episode membership and Y stay frozen; only timestamps inside each episode (and inside training
  episodes) are jittered by U(-j, j). 20 seeds; mean and 2.5-97.5 percentiles are reported.
- DAG-topological oracle: picks the earliest type of S in a topological order of G. It is not learnable from data and only
  shows that the label is (almost) a function of S alone.
Usage: python3 E1_CANONICAL.py <Alarm.csv> <DAG.npy> <Topology.npy|none> <train_days> <gap_s> [thp_graph.npy|none]"""
import sys, numpy as np, pandas as pd, networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
csv, dagp, topp, TRD, GAP = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
Lp = sys.argv[6] if len(sys.argv) > 6 else 'none'
name = csv.split('/')[-2]
d = pd.read_csv(csv).sort_values(['start_timestamp', 'alarm_id', 'device_id'], kind='mergesort').reset_index(drop=True)
G = np.load(dagp).astype(bool); K = len(G); A = G.copy()
for k in range(K): A |= A[:, [k]] & A[[k], :]
AL = None
if Lp != 'none':
    AL = np.load(Lp).astype(bool)
    for k in range(K): AL |= AL[:, [k]] & AL[[k], :]
_DG = nx.DiGraph(); _DG.add_nodes_from(range(K)); _DG.add_edges_from(zip(*np.where(G)))
topo = {a: i for i, a in enumerate(nx.lexicographical_topological_sort(_DG))} if nx.is_directed_acyclic_graph(_DG) else {}
d['grp'] = connected_components(csr_matrix(np.load(topp)), directed=False)[1][d.device_id.values] if topp != 'none' else 0
d['day'] = (d.start_timestamp - d.start_timestamp.min()) / 86400
d['ep'] = -1; e0 = 0
for _, idx in d.groupby('grp').indices.items():
    lab = np.r_[0, np.cumsum(np.diff(d.start_timestamp.values[idx]) > GAP)]; d.loc[idx, 'ep'] = lab + e0; e0 += lab.max() + 1
ep_min = d.groupby('ep').day.min(); ep_max = d.groupby('ep').day.max()
cross = set(ep_min.index[(ep_min < TRD) & (ep_max >= TRD)])          # episodes straddling the boundary are dropped from both sides
train_eps = set(ep_max.index[ep_max < TRD]); test_eps = set(ep_min.index[ep_min >= TRD])
assert not (train_eps & test_eps) and d[d.ep.isin(train_eps)].day.max() < TRD <= d[d.ep.isin(test_eps)].day.min(), 'temporal holdout violated'
print(f"strict holdout: {len(cross)} boundary-crossing episodes ({int(d.ep.isin(cross).sum())} alarms) excluded from train and test")
types_of = d.groupby('ep').alarm_id.apply(lambda s: sorted(set(s)))
man = []
for e in sorted(test_eps):
    S = types_of[e]
    if len(S) < 2 or not any(G[a, b] for a in S for b in S if a != b): continue
    Y = sorted(a for a in S if not any(A[b, a] for b in S if b != a) and any(A[a, c] for c in S if c != a))
    if Y: man.append(dict(ep=e, types=' '.join(map(str, S)), roots=' '.join(map(str, Y))))
MAN = pd.DataFrame(man); MAN.to_csv(f'E1_manifest_{name}.csv', index=False)
pop = set(MAN.ep); Ysets = {r.ep: set(map(int, r.roots.split())) for r in MAN.itertuples()}
freq = d[d.ep.isin(train_eps)].alarm_id.value_counts().reindex(range(K), fill_value=0).values
def evaluate(ts):
    """ts: timestamps aligned with d (possibly jittered). Episode membership and Y are frozen."""
    dd = d.assign(t=ts)
    first = dd.groupby(['ep', 'alarm_id']).t.min()
    ORD = np.zeros((K, K))
    for e, fs in first[first.index.get_level_values(0).isin(train_eps)].groupby(level=0):
        v = fs.droplevel(0)
        a = v.index.values; t = v.values
        ORD[np.ix_(a, a)] += (t[:, None] < t[None, :])
    NET = ORD - ORD.T; glob = NET.sum(1)
    out = []
    for e, fs in first[first.index.get_level_values(0).isin(pop)].groupby(level=0):
        fs = fs.droplevel(0).to_dict(); S = sorted(fs); Y = Ysets[e]
        pick = lambda key: max(S, key=lambda a: (key(a), -a))
        t0 = min(fs.values()); tied = [a for a in S if fs[a] == t0]
        r = {'Y': Y, 'k': len(S),
             'earliest (tie-aware)': {a: 1 / len(tied) for a in tied},
             'T6 episode precedence': {pick(lambda a: sum(NET[a, b] for b in S if b != a)): 1.0},
             'learned global type prior': {pick(lambda a: glob[a]): 1.0},
             'most frequent type': {pick(lambda a: freq[a]): 1.0},
             'random pick': {a: 1 / len(S) for a in S}}
        if topo: r['DAG-topological oracle (not learnable)'] = {min(S, key=lambda a: (topo.get(a, 1e9), a)): 1.0}
        if AL is not None:
            C = [a for a in S if not any(AL[b, a] for b in S if b != a)] or S
            ct = min(fs[a] for a in C); tc = [a for a in C if fs[a] == ct]
            r['THP graph root, then earliest'] = {a: 1 / len(tc) for a in tc}
        out.append(r)
    return out
def metrics(rows):
    M = [k for k in rows[0] if k not in ('Y', 'k')]
    res = {}
    roots_all = sorted({x for r in rows for x in r['Y']})
    prim = {}
    cnt = pd.Series([x for r in rows for x in r['Y']]).value_counts()
    for m in M:
        anyacc = np.mean([sum(p for a, p in r[m].items() if a in r['Y']) for r in rows])
        single = [sum(p for a, p in r[m].items() if a in r['Y']) for r in rows if len(r['Y']) == 1]
        mlrec = np.mean([sum(p for a, p in r[m].items() if a in r['Y']) / len(r['Y']) for r in rows])
        rlm = np.mean([np.mean([r[m].get(x, 0.0) for r in rows if x in r['Y']]) for x in roots_all])
        pr = {}
        for r in rows:
            pr.setdefault(min(r['Y'], key=lambda x: (-cnt[x], x)), []).append(sum(p for a, p in r[m].items() if a in r['Y']))
        res[m] = {'any-root acc': anyacc, 'single-root acc': np.mean(single), 'root-level macro recall': rlm,
                  'primary-root macro acc': np.mean([np.mean(v) for v in pr.values()]), 'multi-label recall': mlrec}
    return pd.DataFrame(res).T
base = evaluate(d.start_timestamp.values.astype(float))
T = metrics(base)
nY = pd.Series([len(r['Y']) for r in base])
print(f"{name}: gap {GAP}s, train days < {TRD} | frozen test population {len(base)} episodes ({(nY > 1).sum()} with >1 structural root) | DAG acyclic: {bool(topo)}")
pd.set_option('display.width', 250); print(T.round(3).to_string())
J = {}
for j in (1, 5, 30):
    vals = {}
    for s in range(20):
        rng = np.random.default_rng(s)
        mt = metrics(evaluate(d.start_timestamp.values + rng.uniform(-j, j, len(d))))['any-root acc']
        for m, v in mt.items(): vals.setdefault(m, []).append(v)
    J[f'+-{j}s'] = {m: f"{np.mean(v):.3f} [{np.percentile(v, 2.5):.3f}; {np.percentile(v, 97.5):.3f}]" for m, v in vals.items()}
print("\nOrder-only jitter (episodes and labels frozen), any-root accuracy, 20 seeds, mean [2.5; 97.5]:")
print(pd.DataFrame(J).to_string())
T.to_csv(f'E1c_{name}_gap{GAP}.csv'); pd.DataFrame(J).to_csv(f'E1c_jitter_{name}_gap{GAP}.csv')
