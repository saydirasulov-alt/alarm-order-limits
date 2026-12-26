# OCC audit

Reference graph: 18 types, 69 edges. Episodes: 2792 (gap 600 s).

## O: order reliability

- testable reference edges (>= 20 untied co-occurrences): 39 of 69
- parent logged first (binomial p < 0.01): 17
- child logged first, i.e. reversed (p < 0.01): 2  (5% of testable edges)
- no reliable order: 20
- pooled parent-first share: 0.701 of untied co-occurrences; 0.682 of all co-occurrences (ties: 0.028)
- robustness to dependence within time blocks (block bootstrap, 0.01 level): 15 of the parent-first and 2 of the reversed verdicts keep an interval that excludes 0.5
- beyond type counts (conditional randomisation test: type labels permuted within episodes, timestamps and per-episode type counts kept): 13 of the parent-first and 1 of the reversed verdicts (12 and 1 with Benjamini-Hochberg control at the same level)
- the randomisation test detects departures from within-episode exchangeability of type labels. A type whose events fall systematically early in episodes for reasons other than causation (type-specific timing, non-stationarity) is also detected.
- reading: this is a calibrated description of logged order, not a certificate of causal direction. An order-based learner is expected to orient reversed edges against the reference; whether the log or the reference is right cannot be decided from timing alone.

## C: convergence of the graph search

- iterations run: 40; cap: 300; edges: 38; verdict: **converged (search stopped because no move improved the score)**
- F1 ceiling implied by the cap (Proposition 3): 1.000

## C: reference ceiling (sensitivity to the unknown overlap rho)

- estimated graph: 38 edges, F1 against the reference 0.523

|   overlap_rho |   max_gap |   exact_estimator_f1_vs_reference_at_k_eq_r |   f1_vs_generating_min |   f1_vs_generating_max |
|--------------:|----------:|--------------------------------------------:|-----------------------:|-----------------------:|
|           0.2 |     0.71  |                                         0.2 |                  0     |                  1     |
|           0.3 |     0.71  |                                         0.3 |                  0     |                  1     |
|           0.4 |     0.71  |                                         0.4 |                  0     |                  1     |
|           0.5 |     0.645 |                                         0.5 |                  0     |                  1     |
|           0.6 |     0.516 |                                         0.6 |                  0.007 |                  1     |
|           0.7 |     0.387 |                                         0.7 |                  0.136 |                  0.91  |
|           0.8 |     0.258 |                                         0.8 |                  0.265 |                  0.781 |
|           0.9 |     0.129 |                                         0.9 |                  0.394 |                  0.652 |
|           1   |     0     |                                         1   |                  0.523 |                  0.523 |

- reading: rho is the unknown share of reference edges that are also edges of the graph that generated the data. The table is a sensitivity analysis over assumed values of rho, not a confidence interval; it becomes informative only when rho is bounded by outside knowledge (verified edge subsets, known perturbations).
