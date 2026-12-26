# Calibration of the OCC order tests (alpha = 0.01, 100 replicates, 12 types)

Rejection rate among testable pairs with no causal relation; the last column is the detection rate of the planted pair.

|                                         |   testable |   rej_binom05 |   rej_rate |   rej_conditional |   planted_detected_conditional |
|:----------------------------------------|-----------:|--------------:|-----------:|------------------:|-------------------------------:|
| A: independent Poisson, unequal rates   |      39.22 |         0.091 |      0.833 |             0.008 |                            nan |
| B: independent, common bursts           |      40    |         0.774 |      0.871 |             0.01  |                            nan |
| P: one planted excitation (other pairs) |      38.85 |         0.112 |      0.845 |             0.01  |                              1 |
