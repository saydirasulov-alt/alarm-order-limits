# G3: hop-differenced direction test (pre-registered)

## 24V_439N_Microwave — train

|   n_a |   hop_acc_a |   raw_acc_a |   abst_hop |   abst_raw |   n_b |   hop_acc_b |   raw_acc_b |   n_c |   hop_acc_c |   raw_acc_c |   n_a2 |   hop2_acc_a |
|------:|------------:|------------:|-----------:|-----------:|------:|------------:|------------:|------:|------------:|------------:|-------:|-------------:|
|    50 |        0.44 |        0.52 |        0.2 |        0.2 |    12 |       0.292 |       0.375 |    19 |       0.579 |       0.737 |     43 |        0.651 |

## 24V_439N_Microwave — test

|   n_a |   hop_acc_a |   raw_acc_a |   abst_hop |   abst_raw |   n_b |   hop_acc_b |   raw_acc_b |   n_c |   hop_acc_c |   raw_acc_c |   n_a2 |   hop2_acc_a |
|------:|------------:|------------:|-----------:|-----------:|------:|------------:|------------:|------:|------------:|------------:|-------:|-------------:|
|    53 |       0.453 |       0.519 |      0.075 |       0.17 |    12 |         0.5 |       0.333 |    19 |       0.395 |       0.763 |     47 |        0.426 |

## 25V_474N_Microwave — train

|   n_a |   hop_acc_a |   raw_acc_a |   abst_hop |   abst_raw |   n_b |   hop_acc_b |   raw_acc_b |   n_c |   hop_acc_c |   raw_acc_c |   n_a2 |   hop2_acc_a |
|------:|------------:|------------:|-----------:|-----------:|------:|------------:|------------:|------:|------------:|------------:|-------:|-------------:|
|    78 |       0.571 |       0.417 |      0.218 |      0.244 |    20 |       0.625 |         0.2 |    26 |       0.558 |       0.654 |     60 |        0.575 |

## 25V_474N_Microwave — test

|   n_a |   hop_acc_a |   raw_acc_a |   abst_hop |   abst_raw |   n_b |   hop_acc_b |   raw_acc_b |   n_c |   hop_acc_c |   raw_acc_c |   n_a2 |   hop2_acc_a |
|------:|------------:|------------:|-----------:|-----------:|------:|------------:|------------:|------:|------------:|------------:|-------:|-------------:|
|    67 |       0.425 |       0.403 |      0.224 |      0.239 |    18 |       0.639 |       0.194 |    26 |       0.404 |       0.654 |     53 |        0.462 |

Pre-registered decision (training period, both networks: hop accuracy on reversed-order edges >= 0.65 AND hop accuracy on all >= raw-order accuracy): **NO-GO for hop differencing** (per network: {'24V_439N_Microwave': False, '25V_474N_Microwave': False})

Accuracy counts D = 0 as 0.5. Raw order = sign of median hop-0 lag. Test period is a replication and does not enter the decision.