# G7: synthetic power analysis (real DAG + topology, OTH)

| network            |   days |   seed | offsets   |   events |   real_3day_events |   F1_at_kE |   dir_acc_true |   n_rev_obs |   dir_acc_rev_obs |
|:-------------------|-------:|-------:|:----------|---------:|-------------------:|-----------:|---------------:|------------:|------------------:|
| 24V_439N_Microwave |      3 |      0 | True      |    35492 |              34948 |      0.949 |          1     |           9 |             1     |
| 24V_439N_Microwave |      3 |      0 | False     |    35492 |              34948 |      0.898 |          0.956 |           9 |             0.444 |
| 24V_439N_Microwave |      3 |      1 | True      |    35440 |              34948 |      0.956 |          1     |           3 |             1     |
| 24V_439N_Microwave |      3 |      1 | False     |    35440 |              34948 |      0.92  |          1     |           3 |             1     |
| 24V_439N_Microwave |     12 |      0 | True      |   141671 |              34948 |      0.971 |          1     |           7 |             1     |
| 24V_439N_Microwave |     12 |      0 | False     |   141671 |              34948 |      0.927 |          0.985 |           7 |             0.714 |
| 24V_439N_Microwave |     12 |      1 | True      |   141347 |              34948 |      0.964 |          1     |           4 |             1     |
| 24V_439N_Microwave |     12 |      1 | False     |   141347 |              34948 |      0.942 |          0.985 |           4 |             0.75  |
| 25V_474N_Microwave |      3 |      0 | True      |    28109 |              27509 |      0.912 |          0.953 |           8 |             1     |
| 25V_474N_Microwave |      3 |      0 | False     |    28109 |              27509 |      0.858 |          0.966 |           8 |             1     |
| 25V_474N_Microwave |      3 |      1 | True      |    27936 |              27509 |      0.919 |          0.973 |           9 |             1     |
| 25V_474N_Microwave |      3 |      1 | False     |    27936 |              27509 |      0.905 |          0.993 |           9 |             0.889 |
| 25V_474N_Microwave |     12 |      0 | True      |   110903 |              27509 |      0.966 |          1     |          16 |             1     |
| 25V_474N_Microwave |     12 |      0 | False     |   110903 |              27509 |      0.885 |          0.939 |          16 |             0.438 |
| 25V_474N_Microwave |     12 |      1 | True      |   110674 |              27509 |      0.966 |          1     |           9 |             1     |
| 25V_474N_Microwave |     12 |      1 | False     |   110674 |              27509 |      0.932 |          0.993 |           9 |             0.889 |

Mean OTH F1 (offsets on):

| network            |     3 |    12 |
|:-------------------|------:|------:|
| 24V_439N_Microwave | 0.953 | 0.967 |
| 25V_474N_Microwave | 0.916 | 0.966 |

Pre-registered decision: **sample size is NOT the explanation; model mismatch**