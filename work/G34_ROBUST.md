# G34: robustness checks (no fits)

## (a) Episode gap

| gap (s) | testable | unshifted PF/CF | 10 s | 30 s | 120 s | median lag on PF edges (s) |
|---|---|---|---|---|---|---|
| 300 | 37 | 19/3 | 15/5 | 11/9 | 6/12 | 34 |
| 600 | 39 | 17/2 | 13/5 | 9/9 | 2/14 | 34 |
| 1200 | 42 | 14/3 | 11/5 | 8/7 | 2/13 | 34 |

## (b) Scale check at other verdict thresholds (rho* = largest ratio of reversed to kept edges on a cycle when every other expert edge is kept in the expert order)

| network | p < 0.05: reversed, rho* | p < 0.01 | p < 0.001 |
|---|---|---|---|
| 24V | 25, 3.0 | 24, 3.0 | 14, 2.0 |
| 25V | 33, 3.0 | 27, 2.0 | 20, 2.0 |

## (c) Edge counts of converged THP

| kind        |   B |   min |   max |
|:------------|----:|------:|------:|
| constructed |  30 |    39 |    39 |
| constructed | 120 |    33 |    33 |
| constructed | 600 |    27 |    27 |
| none        |   0 |    38 |    38 |
| random      |  30 |    38 |    42 |
| random      | 120 |    31 |    35 |
| random      | 600 |    24 |    29 |

Second period (G33): {'none0_0': 47, 'constructed30_0': 44, 'constructed120_0': 40, 'random30_400': 45, 'random30_401': 49}
