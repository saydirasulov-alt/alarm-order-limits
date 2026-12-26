#!/usr/bin/env bash
# Light end-to-end check in a clean environment (minutes, CPU only; no model fitting).
#   python3.11 -m venv venv && . venv/bin/activate && pip install -r requirements.txt && bash reproduce_light.sh
# It reruns (1) the numerical checks of the theory, (2) the G13 simulator and verifies the 40 checksums,
# (3) the OCC audit of the three Huawei benchmarks and compares the reports with the stored ones, (4) the figures.
set -e; cd "$(dirname "$0")/work"; TMP=$(mktemp -d)
python THEORY_CHECKS.py >/dev/null && python THEORY_CHECKS_V3.py >/dev/null && echo "1. theory checks: ran (see THEORY_CHECKS.md, THEORY_CHECKS_V3.md)"
python G13/G13_SIM.py ../data/huawei "$TMP/sim" >/dev/null 2>&1
( cd "$TMP/sim" && grep -v '^#' "$OLDPWD/G13/SIM_SHA256.txt" | sha256sum -c --quiet ) && echo "2. G13 simulator: 40/40 checksums match"
for n in 24V_439N_Microwave:3:60:24V:hop1:1 25V_474N_Microwave:3:60:25V:hop1:1 18V_55N_Wireless:120:600:18V:hop0:0; do
  IFS=: read d td g t hop topo <<<"$n"; H=../data/huawei/$d/$d; T=""; [ "$topo" = 1 ] && T="--topology $H/Topology.npy"
  python occ_audit.py --alarms $H/Alarm.csv --reference $H/DAG.npy $T --train-days $td --gap $g --graph thp_graph_${d}_holdout_${hop}_delta0.1.npy \
      --search-log thp_log_${d}_holdout_${hop}_delta0.1.json --out "$TMP/occ_$t" >/dev/null 2>&1
  diff -q occ_examples/occ_$t.md "$TMP/occ_$t.md" >/dev/null && echo "3. OCC audit $t: report identical to occ_examples/occ_$t.md (Table 1)"
done
python MAKE_FIGS.py >/dev/null 2>&1 && python MAKE_FIG4.py >/dev/null 2>&1 && echo "4. figures 2-5 regenerated in ../paper/figs"
if command -v pdflatex >/dev/null 2>&1; then
  bash MAKE_FIG1_TIKZ.sh && echo "5. Figure 1 regenerated from canonical TikZ source"
else
  echo "5. Figure 1: TikZ source and precompiled vector PDF supplied (pdflatex not available)"
fi
