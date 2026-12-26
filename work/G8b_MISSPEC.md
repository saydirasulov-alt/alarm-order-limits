# G8b: DAG-mismatch dose-response, alone and with repeated alarms (pre-registered, descriptive)

| network            |    p | repeats   |   mean |   std | reproduces_real_gap   |
|:-------------------|-----:|:----------|-------:|------:|:----------------------|
| 24V_439N_Microwave | 0.15 | False     |  0.699 | 0.011 | False                 |
| 24V_439N_Microwave | 0.15 | True      |  0.6   | 0.019 | False                 |
| 24V_439N_Microwave | 0.3  | False     |  0.415 | 0.008 | False                 |
| 24V_439N_Microwave | 0.3  | True      |  0.388 | 0.028 | False                 |
| 24V_439N_Microwave | 0.45 | False     |  0.14  | 0.006 | False                 |
| 24V_439N_Microwave | 0.45 | True      |  0.156 | 0.023 | False                 |
| 25V_474N_Microwave | 0.15 | False     |  0.681 | 0.019 | False                 |
| 25V_474N_Microwave | 0.15 | True      |  0.573 | 0.025 | False                 |
| 25V_474N_Microwave | 0.3  | False     |  0.431 | 0.02  | False                 |
| 25V_474N_Microwave | 0.3  | True      |  0.395 | 0.025 | False                 |
| 25V_474N_Microwave | 0.45 | False     |  0.162 | 0.017 | False                 |
| 25V_474N_Microwave | 0.45 | True      |  0.18  | 0.011 | True                  |

- 24V_439N_Microwave, repeats=False: smallest p reproducing the real range: none of 0.15/0.30/0.45
- 24V_439N_Microwave, repeats=True: smallest p reproducing the real range: none of 0.15/0.30/0.45
- 25V_474N_Microwave, repeats=False: smallest p reproducing the real range: none of 0.15/0.30/0.45
- 25V_474N_Microwave, repeats=True: smallest p reproducing the real range: 0.45