"""Offset stress test for alarm benchmarks (companion of occ_audit.py): writes copies of an alarm log with known per-type offsets added,
so that any graph learner can be re-scored on them (recommendation 5 of the paper).
Usage: python3 occ_inject.py <Alarm.csv> <DAG.npy> <out dir> [--B 10 30 120] [--seeds 0 1 2]
Alarm.csv needs columns alarm_id, device_id, start_timestamp (seconds). For each B it writes
  constructed_B<B>.csv : o_v = round(B (D - tau(v)) / D), tau the longest-path index of the reference DAG, D its depth (causes delayed more than effects)
  aligned_B<B>.csv     : o_v = round(B tau(v) / D) (effects delayed more; control)
  random_B<B>_s<seed>.csv : o_v uniform on the integers in [-B, B]
and offsets.csv with every offset used."""
import sys, os, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('alarm'); ap.add_argument('dag'); ap.add_argument('out'); ap.add_argument('--B', type=int, nargs='+', default=[10, 30, 120]); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); a = ap.parse_args()
d = pd.read_csv(a.alarm); D = np.load(a.dag, allow_pickle=False).astype(bool); np.fill_diagonal(D, False); K = len(D); os.makedirs(a.out, exist_ok=True)
tau = np.zeros(K, int)
for _ in range(K):
    for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
Dm = max(int(tau.max()), 1); rows = []
def write(name, o):
    x = d.copy(); sh = o[x.alarm_id.values]; x['start_timestamp'] = x.start_timestamp + sh
    if 'end_timestamp' in x: x['end_timestamp'] = x.end_timestamp + sh
    x.sort_values('start_timestamp', kind='mergesort').to_csv(os.path.join(a.out, name + '.csv'), index=False); rows.extend(dict(log=name, alarm_id=v, offset_s=float(o[v])) for v in range(K))
for B in a.B:
    write(f'constructed_B{B}', np.round(B * (Dm - tau) / Dm)); write(f'aligned_B{B}', np.round(B * tau / Dm))
    for s in a.seeds: write(f'random_B{B}_s{s}', np.random.default_rng(s).integers(-B, B + 1, K).astype(float))
pd.DataFrame(rows).to_csv(os.path.join(a.out, 'offsets.csv'), index=False); print('wrote', len(a.B) * (2 + len(a.seeds)), 'logs to', a.out)
