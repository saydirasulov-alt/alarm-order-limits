# G2: NPHC (order-free cumulant estimator) on holdout training periods

| network            |   H | primary   |   k_THP |   THP_F1 |   NPHC_F1_at_kTHP |   TP_at_kTHP |   NPHC_F1_at_kexpert |   AUPRC |   prevalence |   dir_acc_all |   n_rev |   dir_acc_reversed_order |   n_fwd |   dir_acc_forward_order |   loss |
|:-------------------|----:|:----------|--------:|---------:|------------------:|-------------:|---------------------:|--------:|-------------:|--------------:|--------:|-------------------------:|--------:|------------------------:|-------:|
| 18V_55N_Wireless   | 300 | True      |      38 |    0.523 |             0.206 |           11 |                0.275 |   0.254 |        0.225 |         0.536 |       2 |                    1     |      17 |                   0.471 |      0 |
| 18V_55N_Wireless   |  60 | False     |      38 |    0.523 |             0.168 |            9 |                0.29  |   0.257 |        0.225 |         0.478 |       2 |                    1     |      17 |                   0.529 |      0 |
| 18V_55N_Wireless   | 900 | False     |      38 |    0.523 |             0.093 |            5 |                0.232 |   0.23  |        0.225 |         0.478 |       2 |                    1     |      17 |                   0.353 |      0 |
| 24V_439N_Microwave | 300 | True      |      79 |    0.352 |             0.13  |           14 |                0.212 |   0.232 |        0.248 |         0.518 |      24 |                    0.542 |      22 |                   0.318 |      0 |
| 24V_439N_Microwave |  60 | False     |      79 |    0.352 |             0.278 |           30 |                0.343 |   0.315 |        0.248 |         0.533 |      24 |                    0.708 |      22 |                   0.364 |      0 |
| 24V_439N_Microwave | 900 | False     |      79 |    0.352 |             0.213 |           23 |                0.263 |   0.27  |        0.248 |         0.504 |      24 |                    0.542 |      22 |                   0.545 |      0 |
| 25V_474N_Microwave | 300 | True      |      70 |    0.266 |             0.202 |           22 |                0.277 |   0.278 |        0.247 |         0.466 |      27 |                    0.556 |      31 |                   0.452 |      0 |
| 25V_474N_Microwave |  60 | False     |      70 |    0.266 |             0.147 |           16 |                0.23  |   0.257 |        0.247 |         0.459 |      27 |                    0.519 |      31 |                   0.452 |      0 |
| 25V_474N_Microwave | 900 | False     |      70 |    0.266 |             0.211 |           23 |                0.25  |   0.268 |        0.247 |         0.534 |      27 |                    0.556 |      31 |                   0.516 |      0 |

Pre-registered decision (primary H = 300 s, both microwave networks need F1@k_THP >= THP F1 + 0.05 AND reversed-order direction accuracy >= 0.60): **NPHC does NOT solve the microwave case; method direction stays motivated**

NPHC is a mandatory baseline either way. H = 60 s and 900 s are sensitivity runs and do not enter the decision.