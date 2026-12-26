"""G20 (pre-registered): swapped temporal split. Train = second period, held out = first. Usage: python G20_PREP.py <huawei root> <out dir>"""
import sys, os, json, numpy as np, pandas as pd
U, OUT = sys.argv[1], sys.argv[2]
for name, trd in (('18V_55N_Wireless', 120.0), ('24V_439N_Microwave', 3.0), ('25V_474N_Microwave', 3.0)):
    P = f'{U}/{name}/{name}'; d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); day = (d.start_timestamp - t0) / 86400
    tag = f'SWAP_{name[:3]}'; Q = f'{OUT}/{tag}/{tag}'; os.makedirs(Q, exist_ok=True); tr, te = d[day >= trd], d[day < trd]
    tr.to_csv(f'{Q}/Alarm.csv', index=False); te.to_csv(f'{Q}/Alarm_test.csv', index=False)
    D = (np.load(f'{P}/DAG.npy', allow_pickle=False) == 1).astype(int); np.fill_diagonal(D, 0); np.save(f'{Q}/DAG.npy', D)
    if os.path.exists(f'{P}/Topology.npy'): np.save(f'{Q}/Topology.npy', np.load(f'{P}/Topology.npy', allow_pickle=False))
    json.dump(dict(name=name, t0=float(tr.start_timestamp.min()), n_dev=int(d.device_id.max()) + 1, train=int(len(tr)), test=int(len(te))), open(f'{Q}/meta.json', 'w')); print(tag, len(tr), len(te), flush=True)
