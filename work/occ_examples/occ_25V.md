# OCC audit

Reference graph: 25 types, 148 edges. Episodes: 4670 (gap 60 s).

## O: order reliability

- testable reference edges (>= 20 untied co-occurrences): 105 of 148
- parent logged first (binomial p < 0.01): 31
- child logged first, i.e. reversed (p < 0.01): 27  (26% of testable edges)
- no reliable order: 47
- pooled parent-first share: 0.527 of untied co-occurrences; 0.468 of all co-occurrences (ties: 0.113)
- robustness to dependence within time blocks (block bootstrap, 0.01 level): 30 of the parent-first and 25 of the reversed verdicts keep an interval that excludes 0.5
- beyond type counts (conditional randomisation test: type labels permuted within episodes, timestamps and per-episode type counts kept): 15 of the parent-first and 22 of the reversed verdicts (14 and 20 with Benjamini-Hochberg control at the same level)
- the randomisation test detects departures from within-episode exchangeability of type labels. A type whose events fall systematically early in episodes for reasons other than causation (type-specific timing, non-stationarity) is also detected.
- reading: this is a calibrated description of logged order, not a certificate of causal direction. An order-based learner is expected to orient reversed edges against the reference; whether the log or the reference is right cannot be decided from timing alone.

## C: convergence of the graph search

- iterations run: 71; cap: 300; edges: 70; verdict: **converged (search stopped because no move improved the score)**
- F1 ceiling implied by the cap (Proposition 3): 1.000

## C: reference ceiling (sensitivity to the unknown overlap rho)

- estimated graph: 70 edges, F1 against the reference 0.266

|   overlap_rho |   max_gap |   exact_estimator_f1_vs_reference_at_k_eq_r |   f1_vs_generating_min |   f1_vs_generating_max |
|--------------:|----------:|--------------------------------------------:|-----------------------:|-----------------------:|
|           0.2 |     0.642 |                                         0.2 |                  0     |                  0.908 |
|           0.3 |     0.642 |                                         0.3 |                  0     |                  0.908 |
|           0.4 |     0.642 |                                         0.4 |                  0     |                  0.908 |
|           0.5 |     0.642 |                                         0.5 |                  0     |                  0.908 |
|           0.6 |     0.543 |                                         0.6 |                  0     |                  0.809 |
|           0.7 |     0.407 |                                         0.7 |                  0     |                  0.673 |
|           0.8 |     0.272 |                                         0.8 |                  0     |                  0.538 |
|           0.9 |     0.136 |                                         0.9 |                  0.13  |                  0.402 |
|           1   |     0     |                                         1   |                  0.266 |                  0.266 |

- reading: rho is the unknown share of reference edges that are also edges of the graph that generated the data. The table is a sensitivity analysis over assumed values of rho, not a confidence interval; it becomes informative only when rho is bounded by outside knowledge (verified edge subsets, known perturbations).
