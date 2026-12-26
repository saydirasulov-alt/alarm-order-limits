# Edge-level: temporal order of expert edges vs THP final status (holdout graphs; order measured on the same training episodes)

forward_share = P(cause alarm first | both present, untied), first-appearance pairing, training episodes (E1_EDGE_ORDER_AUDIT.py).
Exploratory (not pre-registered as a confirmatory test); Mann-Whitney two-sided; edges with no untied co-occurrence excluded.

## 18V_55N_Wireless

| thp_status   |   count |   median |   mean |
|:-------------|--------:|---------:|-------:|
| found        |      28 |    0.776 |  0.71  |
| missed       |      35 |    0.5   |  0.475 |
| reversed     |       5 |    0.348 |  0.335 |

- found vs (missed + reversed): median forward_share 0.776 vs 0.477; Mann-Whitney p = 4.58e-05 (n = 28 vs 40)
- among found edges, Spearman(first_iteration, forward_share) = -0.611 (p = 0.000547)

## 24V_439N_Microwave

| thp_status   |   count |   median |   mean |
|:-------------|--------:|---------:|-------:|
| found        |      38 |    0.671 |  0.647 |
| missed       |      77 |    0.472 |  0.47  |
| reversed     |      13 |    0.441 |  0.393 |

- found vs (missed + reversed): median forward_share 0.671 vs 0.444; Mann-Whitney p = 0.0011 (n = 38 vs 90)
- among found edges, Spearman(first_iteration, forward_share) = -0.272 (p = 0.0982)

## 25V_474N_Microwave

| thp_status   |   count |   median |   mean |
|:-------------|--------:|---------:|-------:|
| found        |      29 |    0.681 |  0.681 |
| missed       |      97 |    0.462 |  0.44  |
| reversed     |      22 |    0.323 |  0.363 |

- found vs (missed + reversed): median forward_share 0.681 vs 0.438; Mann-Whitney p = 2.07e-06 (n = 29 vs 119)
- among found edges, Spearman(first_iteration, forward_share) = -0.203 (p = 0.29)

## pooled

| thp_status   |   count |   median |   mean |
|:-------------|--------:|---------:|-------:|
| found        |      95 |    0.712 |  0.676 |
| missed       |     209 |    0.467 |  0.457 |
| reversed     |      40 |    0.347 |  0.369 |

- found vs (missed + reversed): median forward_share 0.712 vs 0.444; Mann-Whitney p = 7.01e-13 (n = 95 vs 249)
- among found edges, Spearman(first_iteration, forward_share) = -0.330 (p = 0.00108)
