# OCC audit

Reference graph: 24 types, 137 edges. Episodes: 4079 (gap 60 s).

## O: order reliability

- testable reference edges (>= 20 untied co-occurrences): 73 of 137
- parent logged first (binomial p < 0.01): 22
- child logged first, i.e. reversed (p < 0.01): 24  (33% of testable edges)
- no reliable order: 27
- pooled parent-first share: 0.592 of untied co-occurrences; 0.510 of all co-occurrences (ties: 0.139)
- robustness to dependence within time blocks (block bootstrap, 0.01 level): 18 of the parent-first and 21 of the reversed verdicts keep an interval that excludes 0.5
- beyond type counts (conditional randomisation test: type labels permuted within episodes, timestamps and per-episode type counts kept): 13 of the parent-first and 13 of the reversed verdicts (13 and 12 with Benjamini-Hochberg control at the same level)
- the randomisation test detects departures from within-episode exchangeability of type labels. A type whose events fall systematically early in episodes for reasons other than causation (type-specific timing, non-stationarity) is also detected.
- reading: this is a calibrated description of logged order, not a certificate of causal direction. An order-based learner is expected to orient reversed edges against the reference; whether the log or the reference is right cannot be decided from timing alone.

## C: convergence of the graph search

- iterations run: 80; cap: 300; edges: 79; verdict: **converged (search stopped because no move improved the score)**
- F1 ceiling implied by the cap (Proposition 3): 1.000

## C: reference ceiling (sensitivity to the unknown overlap rho)

- estimated graph: 79 edges, F1 against the reference 0.352

|   overlap_rho |   max_gap |   exact_estimator_f1_vs_reference_at_k_eq_r |   f1_vs_generating_min |   f1_vs_generating_max |
|--------------:|----------:|--------------------------------------------:|-----------------------:|-----------------------:|
|           0.2 |     0.731 |                                         0.2 |                  0     |                  1     |
|           0.3 |     0.731 |                                         0.3 |                  0     |                  1     |
|           0.4 |     0.731 |                                         0.4 |                  0     |                  1     |
|           0.5 |     0.634 |                                         0.5 |                  0     |                  0.986 |
|           0.6 |     0.507 |                                         0.6 |                  0     |                  0.859 |
|           0.7 |     0.381 |                                         0.7 |                  0     |                  0.732 |
|           0.8 |     0.254 |                                         0.8 |                  0.098 |                  0.606 |
|           0.9 |     0.127 |                                         0.9 |                  0.225 |                  0.479 |
|           1   |     0     |                                         1   |                  0.352 |                  0.352 |

- reading: rho is the unknown share of reference edges that are also edges of the graph that generated the data. The table is a sensitivity analysis over assumed values of rho, not a confidence interval; it becomes informative only when rho is bounded by outside knowledge (verified edge subsets, known perturbations).
