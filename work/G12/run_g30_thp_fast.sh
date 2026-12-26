#!/bin/bash
# THP part of G30 with the fast exact search (compute amendment 2). Usage: bash run_g30_thp_fast.sh [parallel]
J=${1:-10}; PY=../../env/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for c in 0 2 1 3 4; do for k in 3 1 5 2; do echo "$k $c"; done; done | xargs -P "$J" -n 2 sh -c 'nice -n 15 '"$PY"' G30_THP_FAST.py $0 $1 > g30thp_ds$0_c$1.log 2>&1'
