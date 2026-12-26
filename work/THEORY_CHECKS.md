# Numerical checks for THEORY_v0

1. Theorem 1 construction: observed timestamps identical: True; precedence of every reversed edge holds: True

2. Proposition 2 threshold (reversal admissible iff sup Delta <= 4B) holds on grid B in [10.0, 20.0, 40.0], sup Delta in [5, 200] s: True

3. Illustrative lag-to-offset ratio: median |lag| of expert edges divided by 4B, with B the half-range of the fitted G5 OTH offsets.
   Not an identifiability test: medians replace essential suprema, B is model-based, and Proposition 1 assumes paired incidents and known noise.

| network            |   median_abs_lag_s |   q75_abs_lag_s |   OTH_offset_half_range_B_s |   four_B_s |   illustrative_lag_to_offset_ratio |
|:-------------------|-------------------:|----------------:|----------------------------:|-----------:|-----------------------------------:|
| 18V_55N_Wireless   |                353 |           555.5 |                        45.7 |      182.8 |                                1.9 |
| 24V_439N_Microwave |                 45 |            82   |                        19.2 |       76.9 |                                0.6 |
| 25V_474N_Microwave |                 42 |            60.9 |                        22.2 |       88.8 |                                0.5 |