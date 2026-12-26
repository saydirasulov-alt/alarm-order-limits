# G23 stage 1: moment-guided size selection (development networks)

| network   |   r |   k_THP |   k_hat |   rel_err |   THP_own |   OTH_MGS | OTH_ge_THP   |
|:----------|----:|--------:|--------:|----------:|----------:|----------:|:-------------|
| 18V       |  69 |      38 |     153 |     1.217 |     0.523 |     0.432 | False        |
| 24V       | 137 |      79 |     275 |     1.007 |     0.352 |     0.417 | True         |
| 25V       | 148 |      70 |     296 |     1     |     0.266 |     0.369 | True         |
| CSL1      |  97 |     166 |     696 |     6.175 |     0.738 |     0.245 | False        |
| CSL2      | 150 |     218 |     678 |     3.52  |     0.783 |     0.357 | False        |
| CSL3      |  65 |     108 |     461 |     6.092 |     0.751 |     0.247 | False        |
| CSL4      |  83 |      58 |     389 |     3.687 |     0.284 |     0.267 | False        |
| CSL5      |  93 |     165 |     861 |     8.258 |     0.721 |     0.195 | False        |
| CSL6      |  55 |      10 |     654 |    10.891 |     0.031 |     0.093 | True         |

D12a: within 10% on 0/4 (need 3); D12b: OTH own >= THP own on 3/9 (need 6); D12c: no collapse: True -> **FAIL: stop**
