# G4: topology-aware (ego-network) NPHC

| network            | variant   |   H | primary   |   THP_F1 |   F1_at_kTHP |   TP |   AUPRC |   prevalence |   dir_acc_all |   dir_acc_reversed_order |   n_rev |   n_egos |
|:-------------------|:----------|----:|:----------|---------:|-------------:|-----:|--------:|-------------:|--------------:|-------------------------:|--------:|---------:|
| 24V_439N_Microwave | ego       | 300 | True      |    0.352 |        0.241 |   26 |   0.29  |        0.248 |         0.562 |                    0.667 |      24 |      402 |
| 24V_439N_Microwave | ego       |  60 | False     |    0.352 |        0.213 |   23 |   0.281 |        0.248 |         0.569 |                    0.583 |      24 |      402 |
| 24V_439N_Microwave | ego       | 900 | False     |    0.352 |        0.167 |   18 |   0.24  |        0.248 |         0.467 |                    0.292 |      24 |      402 |
| 24V_439N_Microwave | hop0      | 300 | False     |    0.352 |        0.194 |   21 |   0.259 |        0.248 |         0.518 |                    0.5   |      24 |      372 |
| 24V_439N_Microwave | hop0      |  60 | False     |    0.352 |        0.231 |   25 |   0.28  |        0.248 |         0.562 |                    0.625 |      24 |      372 |
| 24V_439N_Microwave | hop0      | 900 | False     |    0.352 |        0.259 |   28 |   0.298 |        0.248 |         0.591 |                    0.75  |      24 |      372 |
| 25V_474N_Microwave | ego       | 300 | True      |    0.266 |        0.119 |   13 |   0.271 |        0.247 |         0.466 |                    0.519 |      27 |      454 |
| 25V_474N_Microwave | ego       |  60 | False     |    0.266 |        0.092 |   10 |   0.226 |        0.247 |         0.527 |                    0.481 |      27 |      454 |
| 25V_474N_Microwave | ego       | 900 | False     |    0.266 |        0.138 |   15 |   0.242 |        0.247 |         0.473 |                    0.519 |      27 |      454 |
| 25V_474N_Microwave | hop0      | 300 | False     |    0.266 |        0.156 |   17 |   0.261 |        0.247 |         0.507 |                    0.519 |      27 |      418 |
| 25V_474N_Microwave | hop0      |  60 | False     |    0.266 |        0.138 |   15 |   0.254 |        0.247 |         0.493 |                    0.556 |      27 |      418 |
| 25V_474N_Microwave | hop0      | 900 | False     |    0.266 |        0.248 |   27 |   0.287 |        0.247 |         0.466 |                    0.593 |      27 |      418 |

Pre-registered decision (ego, H = 300 s, both networks: F1@k_THP >= THP F1 AND reversed-order direction accuracy >= 0.60): **NO-GO**