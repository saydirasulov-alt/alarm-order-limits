# G5: offset-aware topological Hawkes (OTH) vs its no-offset ablation

| network            | offsets   |   THP_F1 |   F1_at_kTHP |   TP |   AUPRC |   prevalence |   dir_acc_all |   n_rev |   dir_acc_reversed_order |   offset_range_s |   pairs |    nll |
|:-------------------|:----------|---------:|-------------:|-----:|--------:|-------------:|--------------:|--------:|-------------------------:|-----------------:|--------:|-------:|
| 18V_55N_Wireless   | True      |    0.523 |        0.336 |   18 |   0.393 |        0.225 |         0.522 |       2 |                    0.5   |           91.407 |   42556 | 10.005 |
| 18V_55N_Wireless   | False     |    0.523 |        0.355 |   19 |   0.429 |        0.225 |         0.58  |       2 |                    0.5   |            0     |   42556 | 10.364 |
| 24V_439N_Microwave | True      |    0.352 |        0.278 |   30 |   0.308 |        0.248 |         0.569 |      24 |                    0.667 |           38.468 | 1914930 |  7.349 |
| 24V_439N_Microwave | False     |    0.352 |        0.269 |   29 |   0.313 |        0.248 |         0.577 |      24 |                    0.667 |            0     | 1914930 |  7.388 |
| 25V_474N_Microwave | True      |    0.266 |        0.174 |   19 |   0.285 |        0.247 |         0.439 |      27 |                    0.556 |           44.415 |  682886 |  7.579 |
| 25V_474N_Microwave | False     |    0.266 |        0.202 |   22 |   0.296 |        0.247 |         0.392 |      27 |                    0.407 |            0     |  682886 |  7.641 |

Pre-registered decision (24V and 25V: F1@k_THP >= THP F1, reversed-order direction >= 0.60, and >= the no-offset ablation): **NO-GO**