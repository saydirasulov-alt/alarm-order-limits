# G8c: reference ceiling check (G8b rerun, same seeds, scored against generating graph Dg and expert reference D)

| network            |    p | repeats   |   F1_at_kE |   F1_vs_Dg |   overlap_Dg_D |
|:-------------------|-----:|:----------|-----------:|-----------:|---------------:|
| 24V_439N_Microwave | 0.15 | False     |      0.699 |      0.984 |          0.709 |
| 24V_439N_Microwave | 0.15 | True      |      0.6   |      0.813 |          0.709 |
| 24V_439N_Microwave | 0.3  | False     |      0.415 |      0.997 |          0.416 |
| 24V_439N_Microwave | 0.3  | True      |      0.388 |      0.896 |          0.416 |
| 24V_439N_Microwave | 0.45 | False     |      0.14  |      0.999 |          0.14  |
| 24V_439N_Microwave | 0.45 | True      |      0.156 |      0.901 |          0.14  |
| 25V_474N_Microwave | 0.15 | False     |      0.681 |      0.964 |          0.704 |
| 25V_474N_Microwave | 0.15 | True      |      0.573 |      0.793 |          0.704 |
| 25V_474N_Microwave | 0.3  | False     |      0.431 |      0.995 |          0.434 |
| 25V_474N_Microwave | 0.3  | True      |      0.395 |      0.874 |          0.434 |
| 25V_474N_Microwave | 0.45 | False     |      0.162 |      0.996 |          0.162 |
| 25V_474N_Microwave | 0.45 | True      |      0.18  |      0.88  |          0.162 |

- Every run satisfies |F1(D) - F1(Dg)| <= 1 - overlap: True
- Max |F1 vs D - overlap| over runs: 0.155