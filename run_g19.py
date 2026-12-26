"""Runner for G19, G20, G22 (CPU). From the run directory:  python run_g19.py | --status | --collect"""
import os, sys, glob, json, time, zipfile, subprocess, threading
R = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(R, 'work'); G = os.path.join(C, 'G19'); HU = os.path.join(R, 'data', 'huawei'); CS = os.path.join(R, 'data', 'csl')
SW = os.path.join(R, 'data', 'swap'); COL = os.path.join(R, 'data', 'col'); LOGS = os.path.join(R, 'logs19'); PY = sys.executable; os.makedirs(LOGS, exist_ok=True)
MAXPAR = int(os.environ.get('MAXPAR', '6')); ENV = dict(os.environ, OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3', MKL_NUM_THREADS='3', PYTHONWARNINGS='ignore', JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
NETS = ['18V_55N_Wireless', '24V_439N_Microwave', '25V_474N_Microwave']; SWT = ['SWAP_18V', 'SWAP_24V', 'SWAP_25V']; COLT = ['COL_18V_r300', 'COL_18V_r1800', 'COL_24V_r1800', 'COL_25V_r1800']
sem = threading.Semaphore(MAXPAR)
def run(args, cwd, log):
    with sem, open(os.path.join(LOGS, log), 'a') as f:
        f.write(f'\n=== start {time.ctime()} {args}\n'); f.flush(); return subprocess.call([PY, '-W', 'ignore'] + args, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
def fin(log): p = os.path.join(LOGS, log); return os.path.exists(p) and 'DONE' in open(p, errors='ignore').read()
def thp_done(tag): return any('"converged": true' in open(f).read() for f in glob.glob(os.path.join(G, f'thp_log_{tag}_full*.json')))
def thp(tag):
    Q = os.path.join(SW, tag, tag); top = os.path.join(Q, 'Topology.npy'); topo, hop = (top, '1') if os.path.exists(top) else ('none', '0')
    if not thp_done(tag): run([os.path.join(C, 'THP_LEARN.py'), os.path.join(Q, 'Alarm.csv'), os.path.join(Q, 'DAG.npy'), topo, 'full', '0', hop, '0.1', '1', '300', 'BIC'], G, f'THP_{tag}.log')
def job(script, args, log):
    if not fin(log): run([os.path.join(G, script)] + args, G, log)
def worker():
    if len(glob.glob(os.path.join(SW, 'SWAP_*', 'SWAP_*', 'meta.json'))) < 3: run([os.path.join(G, 'G20_PREP.py'), HU, SW], G, 'PREP20.log')
    if not all(os.path.exists(os.path.join(COL, t, t, 'meta.json')) for t in COLT): run([os.path.join(G, 'G17_PREP.py'), HU, CS, COL, '300', '1800'], G, 'PREP22.log')
    ts = [threading.Thread(target=thp, args=(t,)) for t in SWT]
    ts += [threading.Thread(target=job, args=('G19_MULTI.py', [HU, n], f'G19_{n[:3]}.log')) for n in NETS]
    ts += [threading.Thread(target=job, args=('SPLIT_OTH.py', [SW, t], f'OTH_{t}.log')) for t in SWT]
    ts += [threading.Thread(target=job, args=('SPLIT_OTH.py', [COL, t], f'OTH_{t}.log')) for t in COLT]
    for t in ts: t.start()
    for t in ts: t.join()
    open(os.path.join(LOGS, 'ALL_DONE.txt'), 'w').write(time.ctime())
def count(pat): return sum(sum(1 for _ in open(f)) for f in glob.glob(os.path.join(G, pat)))
def status():
    print('G19 multi-start fits:', count('G19_*.jsonl'), '/ 26'); print('G20 swapped-split OTH fits:', count('OTH_SWAP_*.jsonl'), '/ 15')
    for t in SWT:
        lg = os.path.join(LOGS, f'THP_{t}.log'); it = [l for l in open(lg, errors='ignore') if '[iter' in l] if os.path.exists(lg) else []
        print(f'G20 THP {t}:', 'finished' if thp_done(t) else (it[-1].split('INFO:')[-1].strip()[:12] if it else 'waiting'))
    print('G22 rho-sensitivity OTH fits:', count('OTH_COL_*.jsonl'), '/ 20')
    err = [os.path.basename(f) for f in glob.glob(os.path.join(LOGS, '*.log')) if 'Traceback' in open(f, errors='ignore').read()]
    if err: print('ERRORS in:', ', '.join(err))
    print('All done' if os.path.exists(os.path.join(LOGS, 'ALL_DONE.txt')) else 'Still running (or stopped: run again to resume)')
def collect():
    out = os.path.join(R, 'A2_g19_results.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        fs = glob.glob(os.path.join(LOGS, '*')) + glob.glob(os.path.join(G, '*.jsonl')) + glob.glob(os.path.join(G, 'G19_alpha_*.npy')) + glob.glob(os.path.join(G, 'OTH_alpha_*.npy')) + glob.glob(os.path.join(G, 'thp_log_*.json'))
        fs += [x for x in glob.glob(os.path.join(G, 'thp_graph_*.npy')) if '_iter' not in x] + glob.glob(os.path.join(SW, '*', '*', 'meta.json')) + glob.glob(os.path.join(COL, '*', '*', 'meta.json'))
        for f in fs: z.write(f, os.path.relpath(f, R))
    print('Created', out)
if __name__ == '__main__':
    a = sys.argv[1:]
    if '--worker' in a: worker()
    elif '--status' in a: status()
    elif '--collect' in a: collect()
    else:
        subprocess.Popen([PY, os.path.abspath(__file__), '--worker'], cwd=R, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True); print('Started in the background. Check with: env/bin/python run_g19.py --status')
