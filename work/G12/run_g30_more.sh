#!/bin/bash
# Additional G30 workers (same script; a lock file per job prevents duplicates). Usage: bash run_g30_more.sh [parallel]
J=${1:-4}; PY=../../env/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for c in 2 1 0 3 4; do for k in 3 1 5 2; do echo "$k $c"; done; done | xargs -P "$J" -n 2 sh -c 'nice -n 19 '"$PY"' G30_CSL_INJECT.py $0 $1 >> g30_ds$0_c$1.log 2>&1'
