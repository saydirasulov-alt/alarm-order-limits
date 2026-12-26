# G5s: OTH sensitivity (exact compensator, 900 s window)

| network            | variant    |   F1_at_kTHP |   THP_F1 | below_THP   |   secs |
|:-------------------|:-----------|-------------:|---------:|:------------|-------:|
| 24V_439N_Microwave | exact_comp |        0.278 |    0.352 | True        |    308 |
| 24V_439N_Microwave | win900     |        0.278 |    0.352 | True        |    465 |
| 24V_439N_Microwave | both       |        0.278 |    0.352 | True        |    436 |
| 25V_474N_Microwave | exact_comp |        0.174 |    0.266 | True        |    103 |
| 25V_474N_Microwave | win900     |        0.174 |    0.266 | True        |    151 |
| 25V_474N_Microwave | both       |        0.183 |    0.266 | True        |    146 |

G5 conclusion holds (every variant below THP): **True** (G5 reference: 24V 0.278, 25V 0.174)