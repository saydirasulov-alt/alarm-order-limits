#!/bin/bash
# G30 launcher: 20 independent jobs (4 datasets x 5 conditions). Usage: bash run_g30.sh [parallel jobs, default 10]
# Needs: python3 with numpy pandas scipy jax, and gcastle 1.0.4 importable. Run from work/G12 of the archive.
J=${1:-10}
for k in 1 2 3 5; do for c in 0 1 2 3 4; do echo "$k $c"; done; done | xargs -P "$J" -n 2 sh -c 'python3 G30_CSL_INJECT.py $0 $1 > g30_ds$0_c$1.log 2>&1'
echo done; ls G30_ds*_c*.json | wc -l
