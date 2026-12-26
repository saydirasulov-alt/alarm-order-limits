# Extra analyses for the deep review (exploratory)

## F1 at k = k_THP and at k = |reference|

| network            | method         |   k_THP |   F1_at_kTHP |   ref_edges |   F1_at_kref |
|:-------------------|:---------------|--------:|-------------:|------------:|-------------:|
| 18V_55N_Wireless   | OTH offsets    |      38 |        0.336 |          69 |        0.406 |
| 18V_55N_Wireless   | OTH no offsets |      38 |        0.355 |          69 |        0.464 |
| 18V_55N_Wireless   | NPHC pooled    |      38 |        0.206 |          69 |        0.275 |
| 18V_55N_Wireless   | SHP            |      38 |        0.505 |          69 |        0.493 |
| 18V_55N_Wireless   | THP            |      38 |        0.523 |          69 |      nan     |
| 24V_439N_Microwave | OTH offsets    |      79 |        0.278 |         137 |        0.328 |
| 24V_439N_Microwave | OTH no offsets |      79 |        0.269 |         137 |        0.35  |
| 24V_439N_Microwave | NPHC pooled    |      79 |        0.13  |         137 |        0.212 |
| 24V_439N_Microwave | SHP            |      79 |        0.296 |         137 |        0.365 |
| 24V_439N_Microwave | THP            |      79 |        0.352 |         137 |      nan     |
| 25V_474N_Microwave | OTH offsets    |      70 |        0.174 |         148 |        0.291 |
| 25V_474N_Microwave | OTH no offsets |      70 |        0.202 |         148 |        0.311 |
| 25V_474N_Microwave | NPHC pooled    |      70 |        0.202 |         148 |        0.277 |
| 25V_474N_Microwave | SHP            |      70 |        0.229 |         148 |        0.297 |
| 25V_474N_Microwave | THP            |      70 |        0.266 |         148 |      nan     |

## Agreement (Jaccard of top-k_THP edge sets) between estimators and with the expert DAG

| network            | pair               |   mean |   min |   max |
|:-------------------|:-------------------|-------:|------:|------:|
| 18V_55N_Wireless   | between estimators |  0.34  | 0.07  | 0.81  |
| 18V_55N_Wireless   | with expert DAG    |  0.245 | 0.115 | 0.354 |
| 24V_439N_Microwave | between estimators |  0.279 | 0.075 | 0.795 |
| 24V_439N_Microwave | with expert DAG    |  0.155 | 0.069 | 0.213 |
| 25V_474N_Microwave | between estimators |  0.25  | 0.045 | 0.647 |
| 25V_474N_Microwave | with expert DAG    |  0.121 | 0.095 | 0.153 |

| network            | a              | b              |   jaccard |
|:-------------------|:---------------|:---------------|----------:|
| 18V_55N_Wireless   | THP            | OTH offsets    |     0.31  |
| 18V_55N_Wireless   | THP            | OTH no offsets |     0.407 |
| 18V_55N_Wireless   | THP            | NPHC pooled    |     0.07  |
| 18V_55N_Wireless   | THP            | SHP            |     0.81  |
| 18V_55N_Wireless   | OTH offsets    | OTH no offsets |     0.652 |
| 18V_55N_Wireless   | OTH offsets    | NPHC pooled    |     0.134 |
| 18V_55N_Wireless   | OTH offsets    | SHP            |     0.333 |
| 18V_55N_Wireless   | OTH no offsets | NPHC pooled    |     0.134 |
| 18V_55N_Wireless   | OTH no offsets | SHP            |     0.462 |
| 18V_55N_Wireless   | NPHC pooled    | SHP            |     0.086 |
| 18V_55N_Wireless   | THP            | expert DAG     |     0.354 |
| 18V_55N_Wireless   | OTH offsets    | expert DAG     |     0.202 |
| 18V_55N_Wireless   | OTH no offsets | expert DAG     |     0.216 |
| 18V_55N_Wireless   | NPHC pooled    | expert DAG     |     0.115 |
| 18V_55N_Wireless   | SHP            | expert DAG     |     0.338 |
| 24V_439N_Microwave | THP            | OTH offsets    |     0.306 |
| 24V_439N_Microwave | THP            | OTH no offsets |     0.339 |
| 24V_439N_Microwave | THP            | NPHC pooled    |     0.097 |
| 24V_439N_Microwave | THP            | SHP            |     0.386 |
| 24V_439N_Microwave | OTH offsets    | OTH no offsets |     0.795 |
| 24V_439N_Microwave | OTH offsets    | NPHC pooled    |     0.075 |
| 24V_439N_Microwave | OTH offsets    | SHP            |     0.285 |
| 24V_439N_Microwave | OTH no offsets | NPHC pooled    |     0.09  |
| 24V_439N_Microwave | OTH no offsets | SHP            |     0.317 |
| 24V_439N_Microwave | NPHC pooled    | SHP            |     0.105 |
| 24V_439N_Microwave | THP            | expert DAG     |     0.213 |
| 24V_439N_Microwave | OTH offsets    | expert DAG     |     0.161 |
| 24V_439N_Microwave | OTH no offsets | expert DAG     |     0.155 |
| 24V_439N_Microwave | NPHC pooled    | expert DAG     |     0.069 |
| 24V_439N_Microwave | SHP            | expert DAG     |     0.174 |
| 25V_474N_Microwave | THP            | OTH offsets    |     0.228 |
| 25V_474N_Microwave | THP            | OTH no offsets |     0.296 |
| 25V_474N_Microwave | THP            | NPHC pooled    |     0.069 |
| 25V_474N_Microwave | THP            | SHP            |     0.489 |
| 25V_474N_Microwave | OTH offsets    | OTH no offsets |     0.647 |
| 25V_474N_Microwave | OTH offsets    | NPHC pooled    |     0.045 |
| 25V_474N_Microwave | OTH offsets    | SHP            |     0.25  |
| 25V_474N_Microwave | OTH no offsets | NPHC pooled    |     0.053 |
| 25V_474N_Microwave | OTH no offsets | SHP            |     0.373 |
| 25V_474N_Microwave | NPHC pooled    | SHP            |     0.053 |
| 25V_474N_Microwave | THP            | expert DAG     |     0.153 |
| 25V_474N_Microwave | OTH offsets    | expert DAG     |     0.095 |
| 25V_474N_Microwave | OTH no offsets | expert DAG     |     0.112 |
| 25V_474N_Microwave | NPHC pooled    | expert DAG     |     0.112 |
| 25V_474N_Microwave | SHP            | expert DAG     |     0.13  |

## Table 2 with Wilson 95% intervals (24V n = 24, 25V n = 27)

| estimator               | v24               | v25               |
|:------------------------|:------------------|:------------------|
| Patent rule             | 0.12 [0.04, 0.31] | 0.04 [0.01, 0.18] |
| SHP                     | 0.21 [0.09, 0.40] | 0.11 [0.04, 0.28] |
| THP, converged          | 0.25 [0.12, 0.45] | 0.11 [0.04, 0.28] |
| OTH without offsets     | 0.67 [0.47, 0.82] | 0.41 [0.25, 0.59] |
| NPHC, pooled            | 0.54 [0.35, 0.72] | 0.56 [0.37, 0.72] |
| NPHC, ego-networks      | 0.67 [0.47, 0.82] | 0.52 [0.34, 0.69] |
| OTH with offsets        | 0.67 [0.47, 0.82] | 0.56 [0.37, 0.72] |
| OTH, held-out selection | 0.67 [0.47, 0.82] | 0.56 [0.37, 0.72] |

## Edge-order tests: uncorrected p < 0.01 vs Benjamini-Hochberg q < 0.05

| network            |   tested |   raw_fwd |   raw_rev |   BH_fwd |   BH_rev |
|:-------------------|---------:|----------:|----------:|---------:|---------:|
| 18V_55N_Wireless   |       39 |        17 |         2 |       18 |        4 |
| 24V_439N_Microwave |       73 |        22 |        24 |       22 |       25 |
| 25V_474N_Microwave |      105 |        31 |        27 |       33 |       31 |