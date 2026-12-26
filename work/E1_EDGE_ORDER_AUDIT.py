"""Edge-level timestamp-order audit (v2, 2026-10-16), following the independent audit's five requests.

Definitions, fixed before results:
- Episodes are built as in E1_CANONICAL.py: same topology component (if given), gaps <= GAP s, strict holdout. Only
  TRAINING episodes are used here; episodes crossing the train/test boundary are dropped.
- Pairing is FIRST-APPEARANCE only, never nearest-neighbour. In each episode where both a and b occur, t_a and t_b are the
  first start times of types a and b in that episode. One episode gives at most one observation per edge.
- For each expert edge a->b:
    n_total   = episodes containing both types;
    n_forward = t_a < t_b; n_reverse = t_a > t_b; n_tied = t_a == t_b;
    signed delay = t_b - t_a, summarised as median and IQR; |delay| median reported separately.
  The reason an edge is excluded is recorded: 'never co-observed' or 'support < 5'.
- Aggregates:
    pair-weighted P(cause first) = sum(n_forward) / sum(n_total);
    edge-majority share = share of edges (support >= 5) with n_forward > n_reverse.
- Uncertainty: block bootstrap over training episodes, 2,000 resamples. Blocks are calendar days for long logs and hours
  for logs of a week or less, so repeated pairs within one block are not counted as independent observations.
- Permutation null: inside each episode, the set of first-appearance times is randomly re-assigned to the episode's
  types. This keeps type sets, type frequencies and episode time structure, and destroys any type-specific order.
  1,000 permutations; the null distribution of both aggregates and a one-sided p-value are reported.
- Order-only jitter: episode membership is frozen; timestamps are perturbed by U(-j, j) with j = 1, 5, 10, 30 s,
  20 seeds each.
Usage: python3 E1_EDGE_ORDER_AUDIT.py <Alarm.csv> <DAG.npy> <Topology.npy|none> <train_days> <gap_s>"""
import sys, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
csv, dagp, topp, TRD, GAP = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
name = csv.split('/')[-2]
d = pd.read_csv(csv).sort_values(['start_timestamp', 'alarm_id', 'device_id'], kind='mergesort').reset_index(drop=True)
G = np.load(dagp).astype(bool); K = len(G); EDGES = list(zip(*np.where(G)))
d['grp'] = connected_components(csr_matrix(np.load(topp)), directed=False)[1][d.device_id.values] if topp != 'none' else 0
d['day'] = (d.start_timestamp - d.start_timestamp.min()) / 86400
d['ep'] = -1; e0 = 0
for _, idx in d.groupby('grp').indices.items():
    lab = np.r_[0, np.cumsum(np.diff(d.start_timestamp.values[idx]) > GAP)]; d.loc[idx, 'ep'] = lab + e0; e0 += lab.max() + 1
emin, emax = d.groupby('ep').day.min(), d.groupby('ep').day.max()
train = sorted(emax.index[emax < TRD]); n_cross = int(((emin < TRD) & (emax >= TRD)).sum())
assert d[d.ep.isin(train)].day.max() < TRD, 'training episodes reach into the test period'
tr = d[d.ep.isin(train)]
blockscale = 1.0 if TRD > 7 else 1 / 24
block = (emin[train] // blockscale).astype(int)
def first_matrix(ts):
    """episodes x types matrix of first-appearance times (NaN if absent), for timestamps ts aligned with tr"""
    return tr.assign(t=ts).groupby(['ep', 'alarm_id']).t.min().unstack().reindex(columns=range(K))
def edge_counts(F):
    X = F.values; out = np.zeros((len(EDGES), 3))
    for i, (a, b) in enumerate(EDGES):
        ta, tb = X[:, a], X[:, b]; m = ~np.isnan(ta) & ~np.isnan(tb)
        out[i] = [(ta[m] < tb[m]).sum(), (ta[m] > tb[m]).sum(), (ta[m] == tb[m]).sum()]
    return out
def aggregates(cnt):
    tot = cnt.sum(1); ok = tot >= 5
    pw = cnt[:, 0].sum() / max(tot.sum(), 1)
    maj = (cnt[ok, 0] > cnt[ok, 1]).mean() if ok.any() else np.nan
    return pw, maj, cnt[:, 2].sum() / max(tot.sum(), 1)
F = first_matrix(tr.start_timestamp.values.astype(float)); X = F.values
rows = []
for i, (a, b) in enumerate(EDGES):
    ta, tb = X[:, a], X[:, b]; m = ~np.isnan(ta) & ~np.isnan(tb); dt = (tb - ta)[m]
    n = int(m.sum())
    rows.append(dict(cause=a, effect=b, n_total=n, n_forward=int((dt > 0).sum()), n_reverse=int((dt < 0).sum()), n_tied=int((dt == 0).sum()),
                     median_signed_delay_s=np.median(dt) if n else np.nan, q25_s=np.quantile(dt, .25) if n else np.nan,
                     q75_s=np.quantile(dt, .75) if n else np.nan, median_abs_delay_s=np.median(np.abs(dt)) if n else np.nan,
                     status='never co-observed' if n == 0 else ('support < 5' if n < 5 else 'included')))
E = pd.DataFrame(rows); E.to_csv(f'E1_edge_order_{name}.csv', index=False)
cnt0 = E[['n_forward', 'n_reverse', 'n_tied']].values.astype(float)
pw0, maj0, tie0 = aggregates(cnt0)
# block bootstrap over training episodes
rng = np.random.default_rng(0); B = np.array(sorted(block.unique())); ep_by_block = {b: block.index[block == b].values for b in B}
per_ep = {}
for i, (a, b) in enumerate(EDGES):
    ta, tb = X[:, a], X[:, b]
    per_ep[i] = np.stack([(ta < tb), (ta > tb), (ta == tb)], 1).astype(float)   # NaN comparisons are False
row_of = {e: k for k, e in enumerate(F.index)}
bs = []
for _ in range(2000):
    idx = np.concatenate([[row_of[e] for e in ep_by_block[b]] for b in rng.choice(B, len(B), replace=True)])
    bs.append(aggregates(np.array([per_ep[i][idx].sum(0) for i in range(len(EDGES))])))
bs = np.array(bs)
# permutation null: shuffle first-appearance times among the types of each episode
nulls = []
mask = ~np.isnan(X)
for p in range(1000):
    Xp = X.copy(); r = np.random.default_rng(10_000 + p)
    for k in range(len(Xp)):
        cols = np.where(mask[k])[0]
        if len(cols) > 1: Xp[k, cols] = Xp[k, cols][r.permutation(len(cols))]
    nulls.append(aggregates(edge_counts(pd.DataFrame(Xp))))
nulls = np.array(nulls)
# order-only jitter with frozen episodes
J = {}
for j in (1, 5, 10, 30):
    v = np.array([aggregates(edge_counts(first_matrix(tr.start_timestamp.values + np.random.default_rng(s).uniform(-j, j, len(tr)))))[:2] for s in range(20)])
    J[f'+-{j}s'] = f"P(cause first) {v[:,0].mean():.3f} [{np.percentile(v[:,0],2.5):.3f}; {np.percentile(v[:,0],97.5):.3f}] | edge-majority {v[:,1].mean():.3f} [{np.percentile(v[:,1],2.5):.3f}; {np.percentile(v[:,1],97.5):.3f}]"
inc = E[E.status == 'included']
print(f"{name}: {len(EDGES)} expert edges | included {len(inc)}, support<5 {int((E.status=='support < 5').sum())}, never co-observed {int((E.status=='never co-observed').sum())}")
print(f"  training episodes {len(train)} (boundary-crossing dropped: {n_cross}); bootstrap blocks: {len(B)} {'days' if blockscale == 1 else 'hours'}")
print(f"  edge-majority (cause usually first): {int((inc.n_forward > inc.n_reverse).sum())} | reverse: {int((inc.n_forward < inc.n_reverse).sum())} | equal: {int((inc.n_forward == inc.n_reverse).sum())}")
print(f"  pair-weighted P(cause first) = {pw0:.3f} [{np.percentile(bs[:,0],2.5):.3f}; {np.percentile(bs[:,0],97.5):.3f}]  null mean {nulls[:,0].mean():.3f} [{np.percentile(nulls[:,0],2.5):.3f}; {np.percentile(nulls[:,0],97.5):.3f}]  p = {(np.sum(nulls[:,0] >= pw0) + 1) / (len(nulls) + 1):.4f}")
print(f"  edge-majority share     = {maj0:.3f} [{np.percentile(bs[:,1],2.5):.3f}; {np.percentile(bs[:,1],97.5):.3f}]  null mean {nulls[:,1].mean():.3f} [{np.percentile(nulls[:,1],2.5):.3f}; {np.percentile(nulls[:,1],97.5):.3f}]  p = {(np.sum(nulls[:,1] >= maj0) + 1) / (len(nulls) + 1):.4f}")
print(f"  tie share = {tie0:.3f} [{np.percentile(bs[:,2],2.5):.3f}; {np.percentile(bs[:,2],97.5):.3f}]")
print(f"  delays over included edges: median of per-edge SIGNED medians {inc.median_signed_delay_s.median():.1f} s; median of per-edge |delay| medians {inc.median_abs_delay_s.median():.1f} s")
print("  order-only jitter (frozen episodes, 20 seeds):"); [print(f"    {k}: {v}") for k, v in J.items()]
pd.DataFrame({'statistic': ['P_cause_first', 'edge_majority', 'tie_share'], 'point': [pw0, maj0, tie0],
              'boot_lo': np.percentile(bs, 2.5, 0), 'boot_hi': np.percentile(bs, 97.5, 0),
              'null_mean': list(nulls[:, :2].mean(0)) + [np.nan], 'null_lo': list(np.percentile(nulls[:, :2], 2.5, 0)) + [np.nan],
              'null_hi': list(np.percentile(nulls[:, :2], 97.5, 0)) + [np.nan]}).to_csv(f'E1_edge_order_summary_{name}.csv', index=False)
pd.Series(J).to_csv(f'E1_edge_order_jitter_{name}.csv')
