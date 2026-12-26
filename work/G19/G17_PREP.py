"""G17 (pre-registered): write collapsed datasets (burst starts only). Usage: python G17_PREP.py <huawei root> <csl root> <out dir> [rho ...]"""
import sys, os, json, numpy as np, pandas as pd
HU, CS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; RHOS = [float(x) for x in sys.argv[4:]] or [600.0]
SETS = [('18V', f'{HU}/18V_55N_Wireless/18V_55N_Wireless', 120.0), ('24V', f'{HU}/24V_439N_Microwave/24V_439N_Microwave', 3.0), ('25V', f'{HU}/25V_474N_Microwave/25V_474N_Microwave', 3.0),
        ('CSL4', f'{CS}/CSL_ds4/CSL_ds4', 13.5), ('CSL6', f'{CS}/CSL_ds6/CSL_ds6', 15.5)]
for name, P, trd in SETS:
    d = pd.read_csv(f'{P}/Alarm.csv').sort_values(['alarm_id', 'device_id', 'start_timestamp'], kind='mergesort'); t0 = d.start_timestamp.min()
    gap = d.groupby(['alarm_id', 'device_id']).start_timestamp.diff(); n_dev = int(d.device_id.max()) + 1
    D = (np.load(f'{P}/DAG.npy', allow_pickle=False) == 1).astype(int); np.fill_diagonal(D, 0)
    for rho in RHOS:
        c = d[~(gap < rho)].sort_values('start_timestamp', kind='mergesort'); day = (c.start_timestamp - t0) / 86400
        tag = f'COL_{name}_r{int(rho)}'; Q = f'{OUT}/{tag}/{tag}'; os.makedirs(Q, exist_ok=True); cols = ['alarm_id', 'device_id', 'start_timestamp']
        c[day < trd][cols].to_csv(f'{Q}/Alarm.csv', index=False); c[day >= trd][cols].to_csv(f'{Q}/Alarm_test.csv', index=False); np.save(f'{Q}/DAG.npy', D)
        if os.path.exists(f'{P}/Topology.npy'): np.save(f'{Q}/Topology.npy', np.load(f'{P}/Topology.npy', allow_pickle=False))
        json.dump(dict(name=name, rho=rho, t0=float(t0), train_days=trd, n_dev=n_dev, events_all=int(len(d)), events_kept=int(len(c)), train_kept=int((day < trd).sum()),
                       train_orig=int(((d.start_timestamp - t0) / 86400 < trd).sum())), open(f'{Q}/meta.json', 'w'))
        print(tag, 'train', int(((d.start_timestamp - t0) / 86400 < trd).sum()), '->', int((day < trd).sum()), flush=True)
