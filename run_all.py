"""Cross-platform runner (Windows / Linux) for the remaining A2 computations: G11 and G12 (THP, SHP, OTH).
  python run_all.py            start everything in the background (a detached worker); safe to run again: finished work is skipped
  python run_all.py --status   show progress
  python run_all.py --collect  pack results into A2_server_results.zip (no checkpoints, no pickle files)
Optional: set MAXPAR (number of THP datasets in parallel, default = min(3, CPUs // 4))."""
import os, sys, glob, json, time, zipfile, subprocess, threading
R = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(R, 'work'); G12 = os.path.join(CODE, 'G12'); LOGS = os.path.join(R, 'logs')
PY = sys.executable; os.makedirs(LOGS, exist_ok=True)
ENV = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONWARNINGS='ignore',
           XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2')
TRD = {1: 3.5, 2: 3.5, 3: 3.5, 4: 13.5, 5: 3.5, 6: 15.5}
def run(args, cwd, log):
    with open(os.path.join(LOGS, log), 'a') as f:
        f.write(f'\n=== start {time.ctime()} {args}\n'); f.flush()
        return subprocess.call([PY, '-W', 'ignore'] + args, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
def shp_done(k):
    p = os.path.join(G12, 'G12_SHP_results.jsonl')
    return os.path.exists(p) and any(json.loads(l).get('dataset') == k for l in open(p))
def thp_done(k):
    return any('"converged": true' in open(f).read() for f in glob.glob(os.path.join(G12, f'thp_log_CSL_ds{k}_holdout*.json')))
def job_g11(): run(['G11_CONSISTENT.py', os.path.join(R, 'data', 'huawei')], CODE, 'G11.log')
def job_shp():
    for k in range(1, 7):
        if not shp_done(k): run(['G12_SHP.py', os.path.join(R, 'ext', 'SHP'), str(k)], G12, 'G12_SHP.log')
def job_oth():
    for k in (4, 6, 2, 1, 3, 5): run(['G12_OTH.py', str(k)], G12, 'G12_OTH.log')
def job_thp_one(k):
    n = f'CSL_ds{k}'; P = os.path.join(R, 'data', 'csl', n, n); top = os.path.join(P, 'Topology.npy')
    topo, hop = (top, '1') if os.path.exists(top) else ('none', '0')
    run([os.path.join(CODE, 'THP_LEARN.py'), os.path.join(P, 'Alarm.csv'), os.path.join(P, 'DAG.npy'), topo, 'holdout', str(TRD[k]), hop, '0.1', '1', '300', 'BIC'], G12, f'THP_{n}.log')
def job_thp():
    maxpar = int(os.environ.get('MAXPAR', max(1, min(3, (os.cpu_count() or 4) // 4)))); th = []
    for k in (3, 1, 2, 5, 4, 6):
        if thp_done(k): continue
        while sum(t.is_alive() for t in th) >= maxpar: time.sleep(30)
        t = threading.Thread(target=job_thp_one, args=(k,)); t.start(); th.append(t)
    for t in th: t.join()
def worker():
    ts = [threading.Thread(target=f) for f in (job_g11, job_shp, job_oth, job_thp)]
    for t in ts: t.start()
    for t in ts: t.join()
    open(os.path.join(LOGS, 'ALL_DONE.txt'), 'w').write(time.ctime())
def status():
    import csv
    g11 = sum(1 for _ in open(os.path.join(CODE, 'G11_results.csv'))) - 1
    print(f'G11 cells done: {g11}/39')
    p = os.path.join(G12, 'G12_SHP_results.jsonl'); print('G12 SHP datasets done:', sum(1 for _ in open(p)) if os.path.exists(p) else 0, '/6')
    print('G12 OTH runs done:', sum(sum(1 for _ in open(f)) for f in glob.glob(os.path.join(G12, 'G12_OTH_ds*.jsonl'))), '/30')
    for k in range(1, 7):
        lg = os.path.join(LOGS, f'THP_CSL_ds{k}.log')
        if thp_done(k): print(f'THP ds{k}: finished')
        elif os.path.exists(lg):
            it = [l for l in open(lg, errors='ignore') if '[iter' in l]; print(f'THP ds{k}: {it[-1].split("INFO:")[-1].strip()[:40] if it else "started"}')
    print('All done' if os.path.exists(os.path.join(LOGS, 'ALL_DONE.txt')) else 'Still running (or stopped: run "python run_all.py" again to resume)')
def collect():
    out = os.path.join(R, 'A2_server_results.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for base in (LOGS, G12):
            for f in glob.glob(os.path.join(base, '**', '*'), recursive=True):
                b = os.path.basename(f)
                if os.path.isdir(f) or b.endswith(('.pkl', '.pyc')) or '_iter' in b: continue
                z.write(f, os.path.relpath(f, R))
        for b in ('G11_results.csv', 'G11_CONSISTENT.md'):
            if os.path.exists(os.path.join(CODE, b)): z.write(os.path.join(CODE, b), os.path.join('code', b))
    print('Created', out)
if __name__ == '__main__':
    a = sys.argv[1:]
    if '--worker' in a: worker()
    elif '--status' in a: status()
    elif '--collect' in a: collect()
    else:
        kw = dict(creationflags=0x00000008 | 0x00000200) if os.name == 'nt' else dict(start_new_session=True)   # DETACHED_PROCESS | NEW_PROCESS_GROUP
        subprocess.Popen([PY, os.path.abspath(__file__), '--worker'], cwd=R, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
        print('Started in the background. Check progress with:  python run_all.py --status')
