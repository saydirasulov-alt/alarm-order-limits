#!/usr/bin/env python3
"""OCC audit: Order reliability, Convergence, reference Ceiling.

A three-check diagnostic for causal-graph benchmarks built from alarm (event) logs with a reference graph.
  O  Order reliability   per reference edge, how often the parent type is logged before the child type
                         (first appearance in an episode), with a binomial test; edges with reversed or
                         unreliable order cannot be oriented from timing (Theorem 1 of the paper).
  C  Convergence         whether a greedy graph search stopped at its iteration cap, and the F1 ceiling
                         that the cap implies (Proposition 3).
  C  reference Ceiling   how far graph F1 against the reference can be from F1 against the unknown
                         generating graph, as a function of their overlap rho (Proposition 4).

Example
  python occ_audit.py --alarms ../data/huawei/24V_439N_Microwave/24V_439N_Microwave/Alarm.csv \
      --reference ../data/huawei/24V_439N_Microwave/24V_439N_Microwave/DAG.npy \
      --topology ../data/huawei/24V_439N_Microwave/24V_439N_Microwave/Topology.npy \
      --train-days 3 --gap 60 --graph thp_graph_24V_439N_Microwave_holdout_hop1_delta0.1.npy \
      --search-log thp_log_24V_439N_Microwave_holdout_hop1_delta0.1.json --out occ_24V

Inputs: Alarm.csv with columns alarm_id, device_id, start_timestamp (seconds); reference graph as a K x K
0/1 matrix with entry [parent, child]; optional symmetric device topology. No pickle files are read."""
import argparse, json, numpy as np, pandas as pd
from scipy.stats import binomtest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

def order_reliability(alarms, R, topology=None, train_days=None, gap=600.0, min_untied=20, alpha=0.01, n_boot=2000, seed=0, n_perm=2000):
    """Per-edge first-appearance order within episodes (alarms grouped by gaps <= gap on one topology component)."""
    d = alarms.sort_values(['start_timestamp', 'alarm_id', 'device_id'], kind='mergesort').reset_index(drop=True); K = len(R)
    d['grp'] = connected_components(csr_matrix(topology), directed=False)[1][d.device_id.values] if topology is not None else 0
    d['day'] = (d.start_timestamp - d.start_timestamp.min()) / 86400; d['ep'] = -1; e0 = 0
    for _, idx in d.groupby('grp').indices.items():
        lab = np.r_[0, np.cumsum(np.diff(d.start_timestamp.values[idx]) > gap)]; d.loc[idx, 'ep'] = lab + e0; e0 += lab.max() + 1
    if train_days is not None:
        emax = d.groupby('ep').day.max(); d = d[d.ep.isin(emax.index[emax < train_days])]
    Fd = d.groupby(['ep', 'alarm_id']).start_timestamp.min().unstack().reindex(columns=range(K)); F = Fd.values; rows = []
    span = d.start_timestamp.max() - d.start_timestamp.min(); bl = 86400.0 if span > 7 * 86400 else 3600.0          # blocks: days for long logs, hours otherwise
    blk = ((d.groupby('ep').start_timestamp.min().reindex(Fd.index) - d.start_timestamp.min()) // bl).astype(int).values; ub, inv = np.unique(blk, return_inverse=True)
    rng = np.random.default_rng(seed); W = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=n_boot)[:, inv].astype(float)   # block-bootstrap weights per episode
    for p, c in zip(*np.where(R)):
        tp, tc = F[:, p], F[:, c]; m = ~np.isnan(tp) & ~np.isnan(tc); f, r, t = int((tp[m] < tc[m]).sum()), int((tp[m] > tc[m]).sum()), int((tp[m] == tc[m]).sum())
        fw = W @ (m & (np.nan_to_num(tp) < np.nan_to_num(tc))).astype(float); rw = W @ (m & (np.nan_to_num(tp) > np.nan_to_num(tc))).astype(float); sh = fw / np.maximum(fw + rw, 1e-9)
        lo, hi = (np.quantile(sh, [alpha / 2, 1 - alpha / 2]) if f + r else (np.nan, np.nan))
        rows.append(dict(parent=int(p), child=int(c), n_both=f + r + t, n_parent_first=f, n_child_first=r, n_tied=t, parent_first_share=f / (f + r) if f + r else np.nan,
                         p_value=binomtest(f, f + r, 0.5).pvalue if f + r else np.nan, boot_lo=lo, boot_hi=hi))
    E = pd.DataFrame(rows); E['testable'] = (E.n_parent_first + E.n_child_first) >= min_untied
    E['verdict'] = np.where(~E.testable, 'not testable', np.where(E.p_value >= alpha, 'no reliable order', np.where(E.parent_first_share > 0.5, 'parent first', 'child first (reversed)')))
    E['robust'] = E.testable & ((E.boot_hi < 0.5) | (E.boot_lo > 0.5))                                       # block-bootstrap interval excludes 0.5
    # Conditional randomisation test: within each episode the type labels are permuted among its events. Timestamps (hence ties), episode membership and the
    # number of events of each type in each episode are kept; only the assignment of types to event times is randomised. A frequent type is still first more often.
    ep_codes, ep_idx = np.unique(d.ep.values, return_inverse=True); o = np.lexsort((d.start_timestamp.values, ep_idx)); ep_s, t_s, a_s = ep_idx[o], d.start_timestamp.values[o].astype(float), d.alarm_id.values[o]
    P_, C_ = np.where(R); nE = len(ep_codes)
    def diff(types):
        Fm = np.full((nE, K), np.inf); np.minimum.at(Fm, (ep_s, types), t_s); tp, tc = Fm[:, P_], Fm[:, C_]; both = np.isfinite(tp) & np.isfinite(tc)
        return ((tp < tc) & both).sum(0).astype(float) - ((tp > tc) & both).sum(0)
    obs = diff(a_s); null = np.empty((n_perm, len(P_)))
    for b in range(n_perm): null[b] = diff(a_s[np.lexsort((rng.random(len(a_s)), ep_s))])
    mu = null.mean(0); E['null_mean_diff'] = mu; E['p_value_conditional'] = (1 + (np.abs(null - mu) >= np.abs(obs - mu) - 1e-9).sum(0)) / (1 + n_perm)
    E['null_parent_first_share'] = 0.5 + 0.5 * mu / np.maximum(E.n_parent_first + E.n_child_first, 1)
    E['beyond_counts'] = E.testable & (E.p_value_conditional < alpha) & (np.sign(obs - mu) == np.sign(E.parent_first_share - 0.5))
    pv = E.p_value_conditional.where(E.testable); o_ = np.argsort(pv.fillna(2).values); m_ = int(E.testable.sum()); thr = np.zeros(len(E), bool)   # Benjamini-Hochberg over testable edges
    ok_ = [i for i, idx in enumerate(o_[:m_], 1) if pv.values[idx] <= alpha * i / m_]; thr[o_[:max(ok_, default=0)]] = True          # no rejection: nothing is flagged
    E['beyond_counts_bh'] = E.beyond_counts & thr
    T = E[E.testable]; tot = E.n_parent_first.sum() + E.n_child_first.sum(); rv = T[T.verdict == 'child first (reversed)']; pf = T[T.verdict == 'parent first']
    S = dict(reference_edges=int(len(E)), testable_edges=int(len(T)), parent_first=int((T.verdict == 'parent first').sum()), reversed=int((T.verdict == 'child first (reversed)').sum()),
             no_reliable_order=int((T.verdict == 'no reliable order').sum()), reversed_robust_to_blocks=int(rv.robust.sum()), parent_first_robust_to_blocks=int(pf.robust.sum()),
             reversed_beyond_counts=int(rv.beyond_counts.sum()), parent_first_beyond_counts=int(pf.beyond_counts.sum()), reversed_beyond_counts_bh=int(rv.beyond_counts_bh.sum()), parent_first_beyond_counts_bh=int(pf.beyond_counts_bh.sum()), pooled_parent_first_share_untied=float(E.n_parent_first.sum() / tot) if tot else float('nan'),
             pooled_parent_first_share_all=float(E.n_parent_first.sum() / max(E.n_both.sum(), 1)), tie_share=float(E.n_tied.sum() / max(E.n_both.sum(), 1)), episodes=int(d.ep.nunique()))
    S['reversed_share_of_testable'] = S['reversed'] / S['testable_edges'] if S['testable_edges'] else float('nan')
    return E, S

def truncation_ceiling(m, r):
    """Proposition 3: a search that adds at most one edge per iteration and stops after m iterations has F1 <= 2 min(m, r) / (min(m, r) + r)."""
    q = min(m, r); return 2 * q / (q + r)

def convergence(log, r):
    it, cap = log.get('iterations_run'), log.get('max_iter'); conv = log.get('converged')
    out = dict(iterations_run=it, iteration_cap=cap, converged=conv, edges=log.get('edges'))
    if cap is not None: out['f1_ceiling_at_cap'] = truncation_ceiling(int(cap), r)
    out['verdict'] = 'converged (search stopped because no move improved the score)' if conv else ('stopped at the iteration cap: convergence NOT established' if (it is not None and cap is not None and it >= cap) else 'stopping reason not reported')
    return out

def f1(G, R): return 2 * int((G & R).sum()) / (int(G.sum()) + int(R.sum()))

def reference_ceiling(k, r, f1_ref=None, rhos=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """Proposition 4: |F1(G, R) - F1(G, G_gen)| <= 2 min{k, r (1 - rho)} / (k + r); an exact estimator scores rho at k = r."""
    rows = []
    for rho in rhos:
        b = 2 * min(k, r * (1 - rho)) / (k + r); row = dict(overlap_rho=rho, max_gap=b, exact_estimator_f1_vs_reference_at_k_eq_r=rho)
        if f1_ref is not None: row.update(f1_vs_generating_min=max(0.0, f1_ref - b), f1_vs_generating_max=min(1.0, f1_ref + b))
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser(description='OCC audit: Order reliability, Convergence, reference Ceiling')
    ap.add_argument('--alarms', required=True); ap.add_argument('--reference', required=True); ap.add_argument('--topology'); ap.add_argument('--train-days', type=float)
    ap.add_argument('--gap', type=float, default=600.0); ap.add_argument('--min-untied', type=int, default=20); ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--graph', help='estimated graph, K x K 0/1 .npy, entry [parent, child]'); ap.add_argument('--search-log', help='JSON with iterations_run, max_iter, converged'); ap.add_argument('--iteration-cap', type=int)
    ap.add_argument('--out', default='occ_audit'); a = ap.parse_args()
    R = np.load(a.reference, allow_pickle=False) == 1; np.fill_diagonal(R, False); r = int(R.sum()); top = (np.load(a.topology, allow_pickle=False) > 0) if a.topology else None
    E, S = order_reliability(pd.read_csv(a.alarms), R, top, a.train_days, a.gap, a.min_untied, a.alpha); E.to_csv(f'{a.out}_order.csv', index=False)
    md = ['# OCC audit', '', f'Reference graph: {len(R)} types, {r} edges. Episodes: {S["episodes"]} (gap {a.gap:g} s).', '', '## O: order reliability', '',
          f'- testable reference edges (>= {a.min_untied} untied co-occurrences): {S["testable_edges"]} of {S["reference_edges"]}',
          f'- parent logged first (binomial p < {a.alpha:g}): {S["parent_first"]}', f'- child logged first, i.e. reversed (p < {a.alpha:g}): {S["reversed"]}  ({S["reversed_share_of_testable"]:.0%} of testable edges)',
          f'- no reliable order: {S["no_reliable_order"]}', f'- pooled parent-first share: {S["pooled_parent_first_share_untied"]:.3f} of untied co-occurrences; {S["pooled_parent_first_share_all"]:.3f} of all co-occurrences (ties: {S["tie_share"]:.3f})',
          f'- robustness to dependence within time blocks (block bootstrap, {a.alpha:g} level): {S["parent_first_robust_to_blocks"]} of the parent-first and {S["reversed_robust_to_blocks"]} of the reversed verdicts keep an interval that excludes 0.5',
          f'- beyond type counts (conditional randomisation test: type labels permuted within episodes, timestamps and per-episode type counts kept): {S["parent_first_beyond_counts"]} of the parent-first and {S["reversed_beyond_counts"]} of the reversed verdicts ({S["parent_first_beyond_counts_bh"]} and {S["reversed_beyond_counts_bh"]} with Benjamini-Hochberg control at the same level)',
          '- the randomisation test detects departures from within-episode exchangeability of type labels. A type whose events fall systematically early in episodes for reasons other than causation (type-specific timing, non-stationarity) is also detected.',
          '- reading: this is a calibrated description of logged order, not a certificate of causal direction. An order-based learner is expected to orient reversed edges against the reference; whether the log or the reference is right cannot be decided from timing alone.', '']
    res = dict(order=S)
    md += ['## C: convergence of the graph search', '']
    if a.search_log:
        c = convergence(json.load(open(a.search_log)), r); res['convergence'] = c; md += [f'- iterations run: {c["iterations_run"]}; cap: {c["iteration_cap"]}; edges: {c["edges"]}; verdict: **{c["verdict"]}**'] + ([f'- F1 ceiling implied by the cap (Proposition 3): {c["f1_ceiling_at_cap"]:.3f}'] if 'f1_ceiling_at_cap' in c else [])
    elif a.iteration_cap: res['convergence'] = dict(iteration_cap=a.iteration_cap, f1_ceiling_at_cap=truncation_ceiling(a.iteration_cap, r)); md += [f'- a search capped at {a.iteration_cap} iterations cannot exceed F1 {truncation_ceiling(a.iteration_cap, r):.3f} against this reference (Proposition 3)']
    else: md += ['- no search log or iteration cap given; report the cap and whether the search converged.']
    md += ['', '## C: reference ceiling (sensitivity to the unknown overlap rho)', '']; k, fr = r, None
    if a.graph:
        G = np.load(a.graph, allow_pickle=False).astype(bool); np.fill_diagonal(G, False); k, fr = int(G.sum()), f1(G, R); res['estimate'] = dict(edges=k, f1_vs_reference=fr); md += [f'- estimated graph: {k} edges, F1 against the reference {fr:.3f}', '']
    T = reference_ceiling(k, r, fr); T.to_csv(f'{a.out}_ceiling.csv', index=False); md += [T.round(3).to_markdown(index=False), '',
          '- reading: rho is the unknown share of reference edges that are also edges of the graph that generated the data. The table is a sensitivity analysis over assumed values of rho, not a confidence interval; it becomes informative only when rho is bounded by outside knowledge (verified edge subsets, known perturbations).']
    json.dump(res, open(f'{a.out}.json', 'w'), indent=1); open(f'{a.out}.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
if __name__ == '__main__': main()
