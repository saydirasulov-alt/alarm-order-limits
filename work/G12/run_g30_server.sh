#!/bin/bash
# G30 on the server: 20 jobs (4 datasets x 5 conditions), low priority, single-threaded each. Usage: bash run_g30_server.sh [parallel, default 8]
J=${1:-8}; PY=../../env/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for c in 0 2 1 3 4; do for k in 3 1 2 5; do echo "$k $c"; done; done | xargs -P "$J" -n 2 sh -c 'nice -n 19 '"$PY"' G30_CSL_INJECT.py $0 $1 > g30_ds$0_c$1.log 2>&1'
echo finished $(date) > g30_done.flag
