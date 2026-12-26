# Package 10: holdout THP paths, three networks (BIC, delta 0.1, converged)

Main result = graph at the learner's own stopping point. 'Post hoc max' is selected WITH the expert DAG (oracle) and is diagnostic only.
All three paths are holdout (training period only); 18V full-data results stay in the reproduction layer (ITER_CURVE_18V.md).

SHD self-test (1 missing + 1 extra + 1 reversed = 3): PASS

## Graph recovery at the learner's stopping point (holdout)

| network            |   expert_edges |   iterations | converged   |   edges |   TP |   FP |   reversed |   precision |   recall |     F1 |   SHD |   F1_iter20 |   SHD_iter20 |   posthoc_max_F1 |   posthoc_max_iter | monotone   | one_edge_per_step   | map_sha      |
|:-------------------|---------------:|-------------:|:------------|--------:|-----:|-----:|-----------:|------------:|---------:|-------:|------:|------------:|-------------:|-----------------:|-------------------:|:-----------|:--------------------|:-------------|
| 18V_55N_Wireless   |             69 |           40 | True        |      38 |   28 |   10 |          5 |      0.7368 |   0.4058 | 0.5234 |    46 |      0.3371 |           57 |           0.5234 |                 39 | False      | True                | 6179d4c9dac2 |
| 24V_439N_Microwave |            137 |           80 | True        |      79 |   38 |   41 |         13 |      0.481  |   0.2774 | 0.3519 |   127 |      0.1656 |          127 |           0.3519 |                 79 | True       | True                | 33d8962ae075 |
| 25V_474N_Microwave |            148 |           71 | True        |      70 |   29 |   41 |         22 |      0.4143 |   0.1959 | 0.2661 |   138 |      0.1667 |          136 |           0.2698 |                 67 | True       | True                | 6133c3201a04 |

- `monotone`: no edge removed at any step; `one_edge_per_step`: every step before convergence adds exactly one edge (the last step adds none).
- `F1_iter20`: graph after 20 iterations (gcastle default max_iter=20) on the same path.
