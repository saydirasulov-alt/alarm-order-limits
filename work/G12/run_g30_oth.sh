#!/bin/bash
# OTH-only runs for G30 (compute amendment 2026-12-24). Two streams keep peak memory low: CSL 5 one at a time, the others one at a time.
PY=../../env/bin/python
(for c in 0 1 3 4; do nice -n 19 $PY G30_OTH_ONLY.py 5 $c >> g30oth_ds5_c$c.log 2>&1; done) &
(for j in "2 1" "1 3" "3 3" "2 3" "1 4" "3 4" "2 4"; do set -- $j; nice -n 19 $PY G30_OTH_ONLY.py $1 $2 >> g30oth_ds$1_c$2.log 2>&1; done) &
wait
