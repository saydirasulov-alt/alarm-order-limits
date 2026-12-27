# Alarm-Order Limits on Causal Discovery in Telecom Networks

Code, pre-specification protocol and all result files for the paper (revised manuscript of 25 December 2026, *Network*, MDPI; first submitted 25 November 2026).

**Main result.** Alarm timestamps alone cannot orient causal edges between alarm types when reporting delays depend on the alarm type (timing non-identifiability), and graph F1 against an imperfect expert graph is bounded by the overlap between that graph and the true one (reference ceiling). On the Huawei gCastle alarm benchmarks, logged order contradicts the expert direction on 24 and 27 testable microwave edges, the default THP run is truncated (F1 0.337 vs 0.617 at convergence on 18V), and no estimator we pre-specified consistently beats converged THP on the real logs (0.523 / 0.352 / 0.266).

## Quick start
```
pip install -r requirements.txt && pip install --no-deps gcastle==1.0.4
cd work
python THEORY_CHECKS.py && python THEORY_CHECKS_V3.py                 # numerical checks of the theorems (seconds)
python G16_GAP.py ../data/huawei ../data/csl                          # size rule on nine networks (seconds)
python G19/G19_SCORE.py G19/server G11_results.csv ../data/huawei     # robustness tables from stored fits (seconds)
```
Light end-to-end check in a clean environment (minutes, no model fitting): `bash reproduce_light.sh` reruns the theory checks, regenerates the G13 simulated logs and verifies their 40 checksums, reruns the OCC audit of the three Huawei benchmarks and compares the reports with the stored ones (Table 1), and regenerates Figures 2--5; Figure 1 uses the canonical TikZ source and is regenerated when `pdflatex` is installed. The numerical checks were previously run on 25 November 2026 with Python 3.11.18. The present TikZ update only replaces Figure 1 and has been compiled in LaTeX; a new end-to-end clean-environment rerun of all heavy model fits is not claimed. The heavy model fits (THP, SHP, OTH grids) are not part of it; their commands and run times are in the table below.


## OCC audit (Order reliability, Convergence, reference Ceiling)
`work/occ_audit.py` runs the three checks of the paper on any alarm benchmark with a reference graph, in seconds and without fitting a model:
```
cd work; H=../data/huawei/24V_439N_Microwave/24V_439N_Microwave
python occ_audit.py --alarms $H/Alarm.csv --reference $H/DAG.npy --topology $H/Topology.npy --train-days 3 --gap 60 \
    --graph thp_graph_24V_439N_Microwave_holdout_hop1_delta0.1.npy --search-log thp_log_24V_439N_Microwave_holdout_hop1_delta0.1.json --out occ_24V
```
It writes a report (`occ_24V.md`), per-edge order statistics (`occ_24V_order.csv`) and the reference-ceiling table (`occ_24V_ceiling.csv`). Reports for the three Huawei benchmarks are in `work/occ_examples/` and reproduce Table 1 of the paper (24V: 73 testable edges, 22 parent-first, 24 reversed, of which 13 and 13 remain significant in the conditional randomisation test).
`python occ_calibration.py` checks the false-positive rate of the order tests on simulated logs without causal relations (`occ_calibration.md`).
Input format: `Alarm.csv` with columns `alarm_id, device_id, start_timestamp`; graphs as K x K 0/1 `.npy` matrices with entry `[parent, child]`.

## How to cite
```bibtex
@article{saydirasulov2026alarmorder,
  title   = {Alarm-Order Limits on Causal Discovery in Telecom Networks},
  author  = {Saydirasulov, Norkobil and Zohirov, Kudratjon and Davronbekov, Dilmurod and Rakhimov, Kholmurot and Alimov, Khakim and Khudoykulov, Shohruh and Kurbanov, Janibek and Kamalov, Shukhrat and Choryorkulov, Giyos and Boboeva, Feruza and Khayrullaev, Alisher},
  journal = {Network},
  year    = {2026},
  note    = {Submitted}
}
```

## Contents

Self-contained: every script below runs from `work/` with the data in `data/`. No pickle files, no UNICON material.
SHP's official code is not included (no licence file); see requirements.txt for the clone command (commit ab5523b).

## Setup
```
conda create -p ./env python=3.11 -y && conda activate ./env
pip install -r requirements.txt && pip install --no-deps gcastle==1.0.4
git clone https://github.com/DMIRLAB-Group/SHP ext/SHP && git -C ext/SHP checkout ab5523b6c93e441b1b3303723a09f4730e1f9836
cd work; H=../data/huawei
```

## What reproduces what (all outputs are written next to the scripts, in work/)
| Result in the paper | Command (from work/) | Output | Time (CPU) |
|---|---|---|---|
| Synthetic gates (NPHC, OTH) | `python TEST_NPHC_SYNTH.py`; `python TEST_OTH_SYNTH.py consistent` | PASS | NPHC ~1 min; OTH ~3-6 min single-core (two 3000-step fits) |
| Theory checks (Thm 1, Prop 1, anchors) | `python THEORY_CHECKS.py` | THEORY_CHECKS.md | seconds |
| THP converged (18V full / holdout; 24V, 25V holdout) | `python THP_LEARN.py $H/<net>/<net>/Alarm.csv $H/<net>/<net>/DAG.npy <Topology.npy or none> <full or holdout> <days> <hop> 0.1 1 300 BIC` | thp_log_*.json | hours |
| THP iteration curve, Fig. 2 | `python ITER_CURVE.py $H/18V_55N_Wireless/18V_55N_Wireless/DAG.npy` (needs the 18V full-run per-iteration graphs from THP_LEARN) | ITER_CURVE_18V.* | — |
| Edge-order audit, Table 1 and Fig. 3 | `python E1_EDGE_ORDER_AUDIT.py <Alarm.csv> <DAG.npy> <Topology.npy or none> <train_days> <gap_s>` per network; `python PKG10_ANALYSIS.py $H` (needs the converged holdout THP graphs) | E1_edge_order_*.csv, PKG10_EDGE_LEVEL.csv | minutes |
| G2 NPHC pooled | `python G2_NPHC_RUN.py $H` | G2_NPHC.md | minutes |
| G3 hop differencing | `python G3_HOP_DIFF.py $H` | G3_HOP_DIFF.md | minutes |
| G4 ego NPHC | `python G4_EGO_NPHC.py $H` | G4_EGO_NPHC.md | ~1 h |
| G5 OTH | `python G5_OTH_RUN.py $H` | G5_OTH.md, G5_*.npy | ~30 min |
| G6 certified orientation test | `python G6_COT.py $H` | G6_COT.md | minutes |
| G7 power analysis | `python G7_POWER.py $H` | G7_POWER.md | ~1 h |
| G8 / G5s misspecification | `python G8_MISSPEC.py $H` | G8_MISSPEC.md, G5s.md | hours |
| G8b dose-response | `python G8b_MISSPEC.py $H` | G8b_MISSPEC.md | hours |
| G8c reference ceiling, Fig. S1 | `python G8c_REFCEIL.py $H` | G8c_REFCEIL.md | hours |
| G9 held-out selection | `python G9_SELECT.py $H` | G9_SELECT.md | hours |
| G10 SHP / patent rule | `python G10_SHP.py $H ../ext/SHP <net> 5`; `python G10_PTR.py $H` | G10_*.md | ~1 h |
| G11 consistent objective (Table 3) | `python G11_CONSISTENT.py $H` (resumes from G11_results.csv; delete it to rerun all 39 cells) | G11_CONSISTENT.md | ~6 h on 28 cores |
| Figure 1 (redesigned OCC workflow and 24V summary) | `bash MAKE_FIG1_TIKZ.sh` (requires `pdflatex`) | ../paper/figs/fig_occ_schema.pdf | seconds |
| Figures 2-4, S1 and S2 | `python MAKE_FIGS.py` (style in `figstyle.py`) | ../paper/figs/*.pdf, ../paper/figs_600dpi/*.png | seconds |
| G12 CSL datasets (Table S3) | `python ../run_all.py` from the release root (THP, SHP, OTH); `python G12/G12_CHEAP.py` (patent rule, NPHC, order audit) | G12/server/, G12_summary.csv | days on 28 cores |
| G13 all estimators on the simulator; G14 gamma | `python ../run_g13.py` from the release root | G13/server/G13_SIMBASE.md, G14_GAMMA.md | hours |
| G15 dispersion-ordering estimator (gate) | `python G15/G15_DO.py sim <dir with the G13 simulated logs>` | G15/G15_GATE.md | minutes |
| Theory check for Proposition 5 | `python THEORY_CHECKS_V3.py` | THEORY_CHECKS_V3.md | seconds |
| G16 size rule; edge bootstrap | `python G16_GAP.py $H ../data/csl`; `python STATS_LIGHT.py $H ../data/csl` | G16_GAP.md, STATS_LIGHT.md | seconds |
| G17 re-raised alarms removed (Table S5) | `python G17/G17_PREP.py $H ../data/csl ../data/col 600 300 1800`; `python ../run_g17.py` (THP, SHP); `python G17/G17_OTH.py ../data/col COL_18V_r600 ...`; `python G17/G17_SCORE.py` | G17/G17_COLLAPSE.md | hours |
| G23 moment-guided size rule (negative) | `python G23/G23_MGS.py $H ../data/csl` | G23/G23_STAGE1.md | seconds |
| G24 conditional count model TCCM (negative); G25 count skeleton + OTH orientation (negative) | `python G24/G24_STAGE_A.py $H`; `python G24/G24_SKELETON.py $H`; `python G25/G25_STAGE1.py $H ../data/csl` | G24/G24_STAGE_A.md, G25/G25_STAGE1.md | minutes |
| G18 frozen test of the size rule (Fig. S2) | `python G18/G18_FROZEN_GAP.py <G13 simulated logs> <dir with score_OTH.npy> <THP graph dir>`; `python MAKE_FIG4.py` | G18/G18_FROZEN.md | seconds |
| G19 restarts / steps / wider grid; G20 swapped split (Table S6); G22 rho sensitivity | `python ../run_g19.py` from the release root, then `python G19/G19_SCORE.py G19/server G11_results.csv $H` | G19/G19_ROBUST.md | ~12 h on 28 cores |
| G21 dispersion estimator vs duration and strength | `python G21/G21_DISP.py $H 24V_439N_Microwave` (and 25V); `python G21/G21_SUM.py` | G21/G21_DISP.md | minutes |

Figure and table numbers are those of the revised manuscript; numbers with the prefix S are in its Supplementary Materials. The protocol file keeps its original headings ("Pre-registration"), which mean specification in this dated internal file before the run, not registration in a public registry.

Decisions: every pre-specification and its result is in A2_PROTOCOL.md, in the order written (UNICON-related planning lines redacted in this copy). The protocol line "No external LLM service is used" refers to that non-public data, which was never sent to any external service and is not part of this study; the use of AI tools on the public data and the manuscript is disclosed in the Acknowledgments of the paper.
Quick check of the G11 decision: per network, take the offsets=True row of G11_results.csv with minimum heldout_nll and compare F1_at_kTHP with THP_F1.
Data: data/huawei (gCastle-hub 2021 alarm datasets) and data/csl (gCastle-hub csl_espk, commit 1858e9c), MIT licence, with sha256 manifests.
Note: "heldout_nll" in the result files is the held-out value of the smoothed surrogate objective, not a calibrated predictive log-likelihood.

Stored outputs: the result files of every experiment (CSV / JSONL / .npy score matrices, THP graphs and logs) are included, so the scoring scripts can be rerun without refitting.
Runners (run_all.py, run_g13.py, run_g17.py, run_g19.py) are started from the release root and call the scripts in `work/`.
Simulated logs of G13 are not stored (regenerate with `python G13/G13_SIM.py $H <out dir>`; fixed seeds). The generator is deterministic: `work/G13/SIM_SHA256.txt` lists the SHA-256 of every regenerated file, so a regeneration can be checked with `sha256sum -c`.

### Updated Figure 1 (25 November 2026)

Figure 1 now uses original, editable TikZ source (`paper/figs/fig_occ_schema.tikz`) with a restrained two-panel journal layout. Recreate with `bash work/MAKE_FIG1_TIKZ.sh` (requires LaTeX/TikZ). A standalone wrapper is in `paper/figs/fig_occ_schema_standalone.tex`; a compiled PDF, SVG and 600-dpi PNG are also provided. The older Python/SVG figure scripts in `work/` are retained for provenance only; they are not authoritative for Figure 1 and are no longer called from `reproduce_light.sh`. This figure-only update does not change experimental data or conclusions. The legacy renderer is preserved as `work/MAKE_FIG_OCC_legacy.py`; it produces the former layout and should not be used for final-submission graphics. For the new renderer, install `requirements.txt` (including `svgwrite` and `cairosvg`).

## Added in the revision
- `work/G37B_EQUAL_SIZE.py`, `work/G37B_results.csv`: OTH scored at the edge count of converged THP for each seed (amendment to G37, written before the fits).
- `work/X40_RESOLUTION.py`, `work/X40_results.csv` (exploratory), `work/G40_results.csv` (pre-specified in the internal protocol, `--gen 1 --res 1,10,60`, seeds 610-619): timestamp resolution with and without the offset term of OTH.
- `work/G38_LEVELS.py`, `work/G38_results.csv`: each simulation artefact alone at three severities, ten seeds (pre-specified in the internal protocol; 259 of 260 fits, see the protocol).
- `work/G39_BOUNDED_REVERSAL.py`, `work/G39_results.csv`: exact number of expert edges that a bounded offset shift can reverse (integer programme, enumeration check, forward simulation).
- The manuscript text is not part of this repository; `paper/` holds only the figures that the scripts regenerate. `NUMBER_AUDIT.py`, `TEXT_METRICS.py` and `REVISION_EVIDENCE.py` take the manuscript `.tex` file as an argument and are included for transparency; their stored outputs (`*.md`) are from the submitted revision.
- `work/G37_OTH_SEEDS.py`, `work/G37_results.csv`: OTH on the twenty random-offset seeds of G36, paired with converged THP (pre-specified in the internal protocol).
- `work/SCALE_CHECK_SUPPORTED.py`, `work/SCALE_CHECK_SUPPORTED.md`: the same linear programme with only the significantly parent-first edges kept (no cycle, no bound; Remark 4).
- `work/SCALE_CHECK.py`: scale check for Theorem 1 (depth and edge gap of the expert DAGs; linear programme for the partial reversal).
- `work/G26_COMBINED.py`, `work/G26_results.csv`: combined artefacts and ten-seed dose-response (pre-specified in `A2_PROTOCOL.md` before the run).
- `work/G27_GRID.py` and `work/G27_*.csv`: polling-grid detection and direction test (protocol entry and amendment in `A2_PROTOCOL.md`).
- `work/G28_INJECT.py`, `work/G28_*.csv`, `work/MAKE_FIG_G28.py`: known offsets injected into the real logs (protocol entry, amendment and outcome in `A2_PROTOCOL.md`).
- `work/G29_OTHERS.py`, `work/G29_*.csv`: other estimators, finer grid and lag measurement under the injected offsets.
- `work/G12/G30_CSL_INJECT.py`, `work/G12/G30_CHEAP.py`, `work/G12/G30_OTH_ONLY.py`, `work/G12/G30_THP_FAST.py` with their run scripts: injected offsets on the CSL datasets (pre-specified in the internal protocol). Results: `G30_cheap_results.csv` (order audit, lagged-correlation rule), `G30_oth_results.csv` and `G30_oth_json/` (OTH), `G30_thp_results.csv` and `G30_thp_json/` (converged THP, fast exact search; see the compute amendments in `A2_PROTOCOL.md`), `G30_original_traces/` (score sequences of the original gCastle search used to validate the fast search).
- `work/G31_CERT.py`, `work/G31_results.csv`: Proposition 1 as a conditional certificate with episode pairing.
- `work/occ_inject.py`: offset stress test, writes shifted copies of any alarm log (constructed, aligned and random offsets).
- `work/G32_CONTROLS.py`, `work/G32_*_results.csv`: controls for the injected offsets (aligned shift, THP kernel setting).
- `work/G33_SECOND_PERIOD.py`, `work/G33_*.csv`: injected offsets on the second period of 18V.
- `work/THEORY_CHECKS_V4.py`, `work/PREREG_AUDIT.py`, `work/TEXT_METRICS.py`, `work/REVISION_EVIDENCE.py` and their `.md` outputs: checks behind the response to reviewers (REVISION_EVIDENCE.py reads `ttpm.py` from the installed package for the default-cap check: `pip install gcastle==1.0.4`; without it that one check fails).
- `work/G34_ROBUST.py`, `work/G35_SHP_INJECT.py` (needs the official SHP code, which is not redistributed), `work/G36_SEEDS.py` and their result files: episode gap, verdict threshold and graph size; SHP under injected offsets on the three networks; twenty seeds of random offsets for THP.
