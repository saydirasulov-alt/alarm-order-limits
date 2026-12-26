# A2: agent loop with new evidence sources (pre-registration, written 2026-10-16, before any A2 result)

## Why A2
A1 (frozen 2026-10-14) gave no advantage over the fixed T3>T2 order, on Mar-Jul and again on Aug-Sep 2026 (dAP -0.02 [-0.06; +0.03]). All four A1 tools read the same alarm rows, so choosing between them adds no information. A2 adds tools that bring information the alarm rows do not carry. Nothing in A1 or B4 is changed.

## New tools (all learned only from data before the decision time)
- T6 history_pair_prior: how often each pair of alarm types co-occurred in past episodes. On Huawei 18V it separated true cause->effect pairs with AP 0.82, against 0.27 for M1.
- T7 learned_cause_graph: a cause->effect graph between alarm types, learned by THP/TTPM (gcastle) on the training period only. Output: the candidate root alarms of the episode. It is accepted as a tool only if, on Huawei development data, it beats "earliest alarm" for picking the root.
- [redacted in the shared copy: UNICON-related planning; not shared without UNICON.UZ permission]

## Agent outputs
1. An action for each episode: ESCALATE / REVIEW / LOG (as in B4).
2. A root-cause alarm and the evidence that supports it (new in A2).

## Policy (rule-based, no LLM; fixed before testing)
- Start from A1's free header and its stopping rule.
- Call T7 only when an episode has at least 2 alarm types. Call T6 only when T7's candidate roots disagree with "earliest alarm".
- Budget: B = 1..4 calls, as in A1.

## Baselines, stated in advance
- Root cause: earliest alarm; the type on the most devices; random pick.
- Action: fixed T3>T2 + stop; B4; devices rule; M1.
- A fixed order that always calls T7 and then T6, with no adaptivity. This is the key control: A2 has to beat it to show that adaptivity, and not just the new tools, helps.

## Data and splits
- Development: Huawei 18V_55N_Wireless (days 0-120 train, 120-240 test); 24V/25V Microwave (days 0-3 train, 3-6 test). Ground truth is the expert DAG.
- [redacted in the shared copy: UNICON-related planning; not shared without UNICON.UZ permission]
- [redacted in the shared copy: UNICON-related planning; not shared without UNICON.UZ permission]

## Success criteria
A2 is reported as useful only if both hold:
- (a) on Huawei test data, its root-cause accuracy beats both "earliest alarm" and the T7>T6 fixed order (week-block bootstrap CI above 0);
- [redacted in the shared copy: UNICON-related planning; not shared without UNICON.UZ permission]

Otherwise the negative result is reported as it is.

## Data rules
UNICON data stays local. No external LLM service is used. Huawei data is MIT-licensed.

## Audit response and E1 (2026-10-16, after the independent audit)
- G3 (new method): NO-GO, as the auditor recommended. The T6 85% figure is withdrawn as a method claim.
- E1_TYPE_PRIOR_CONTROL.py implements the audit fixes:
  - alarms with the same timestamp are treated as tied and never counted as precedence;
  - the "earliest" rule scores tied first alarms by expected value;
  - deterministic tie-breaking by alarm_id;
  - every method is scored on the same episode population, which no longer has an order condition;
  - results are also reported as root-type macro accuracy, excluding the dominant root type, on rare root types only, and under timestamp jitter of ±1, ±5 and ±30 s.
- Learned THP graphs are now included in the package: thp_graph_*.npy.
- Key observation: a DAG-derived "structural root" label depends only on which alarm types appear in the episode, not on their order, devices or timing. Any good global ordering of alarm types therefore solves the task. With this label, episode-specific information cannot be shown to help (E2). E3 needs incident-level root labels that were not derived from the DAG.

## Package 5 (2026-10-16)
- E1_CANONICAL.py now enforces a strict temporal holdout. Episodes that cross the train/test boundary are excluded from both sides, and an assert guards this.
  - Excluded: 18V 0 episodes; 24V 1 episode (6 alarms); 25V 2 episodes (229 alarms).
  - Effect: any-root accuracy unchanged on all three datasets. On 25V the global-prior macro figures move slightly: root-level 0.257 to 0.260, primary-root 0.289 to 0.309.
- E1_EDGE_ORDER_AUDIT.py checks, for every expert edge, whether the cause or the effect appears first in training episodes, plus tie share and delay. It also profiles each alarm type (in/out degree, global-prior rank, root share).
  - 18V: the cause appears first in 40 of 58 observed edges; pair-weighted P(cause first) = 0.68; median |delay| about 74 s.
  - 24V: 50 of 107 cause-first (52 effect-first); P(cause first) = 0.51; ties 14%; median |delay| 5.5 s.
  - 25V: 70 of 142 cause-first (69 effect-first); P(cause first) = 0.47; ties 11%; median |delay| 7 s.
  - Global-prior top ranks on 24V and 25V include mostly-effect types (in-degree 13, out-degree 1) that are almost never structural roots.
- Working hypothesis, still to be tested: order-based root picking works only when cause-effect delays are long compared with timestamp resolution and tie rate.

## G1: TTPM reproduction (2026-10-16)
- gcastle 1.0.4 TTPM was run on the full 18V_55N_Wireless data with no topology, max_hop=0, delta=0.1, max_iter=20 and the BIC penalty.
- It learned 20 edges: precision 0.750, recall 0.217, F1 0.337. The published gcastle-hub README value is 0.5765, so it was NOT reproduced.
- Training on only the first half of the data gave the same 20 edges.
- Still unchecked: the README's exact settings (epsilon, delta, penalty, prior knowledge, preprocessing), the gcastle version it used, and whether the README number counts edges after removing reciprocal or undirected pairs.

## THP protocol unified (2026-10-16, after audit of package 5)
- THP_LEARN.py replaces ext_thp.py and ttpm_repro.py. It learns graphs only, in one of two modes:
  - `full`: learns on all alarms and reports graph F1, for reproducing published results.
  - `holdout`: learns only on alarms before train_days; no test-period alarm is ever used.
- Root-cause evaluation of any learned graph is done only through E1_CANONICAL.py on the frozen manifests. The old ext_thp.py root-pick numbers used a different episode population and are not compared with E1.
- delta, max_hop, epsilon and max_iter are explicit arguments. Every run logs its settings and package versions to JSON.
- Note: in holdout mode, episodes that cross the boundary contribute their training-period alarms to THP. E1 drops such episodes from its own training statistics. No test-period information enters either.

## THP checkpoint/resume (2026-10-16, after audit of package 6)
- THP_LEARN.py overrides only TTPM._hill_climb with a line-by-line copy of the gcastle 1.0.4 logic. After each completed outer iteration it saves the search state and a sha256 fingerprint of the data and settings.
- Running the same command again resumes from the last completed iteration. If the fingerprint does not match, it refuses to resume.
- An interim graph is saved after every iteration, so a killed run no longer loses everything.
- TEST_THP_RESUME.sh on 18V: PASS. The uninterrupted run, the run stopped after 3 iterations and resumed, and the packaged graph are bit-identical (20 edges, F1 0.3371).
- Versions: final reproduction must use requirements.txt in a fresh virtual environment. The auditor's environment differs in its numpy and pandas versions.

## Package 8: equivalence of checkpointed THP with unmodified gcastle (2026-10-16)
Facts checked in gcastle 1.0.4 ttpm.py:
- (i) It uses no random numbers: no random, seed or shuffle anywhere.
- (ii) `_em()` re-initialises alpha and mu on every call, so no optimizer state is carried between candidate graphs.
- (iii) `learn()` uses only the edge matrix returned by `_hill_climb()`.
- (iv) The only object state `_hill_climb` touches is `_effect_tensor_decays`. It is computed deterministically at the start and recomputed on resume.

The full search state is therefore (edge_mat, result, l_ret, next_iter), and that is what the checkpoint stores.

Control-flow differences from the original `_hill_climb`. All are I/O or test hooks; none touches the search:
- (1) the state is pickled after each completed outer iteration, written atomically with tmp + os.replace;
- (2) an interim graph is saved for each iteration;
- (3) on resume, the stored state replaces the initial EM call;
- (4) a run whose checkpoint is already marked done returns the stored result;
- (5) `--stop-after N` raises an exception after iteration N, and only when that flag is given.

TEST_THP_EQUIV.py on 18V holdout: PASS. Unmodified gcastle, THP_LEARN uninterrupted, and THP_LEARN stopped after 3 iterations then resumed are bitwise identical in:
- edge matrix;
- likelihood (-133085.725938);
- alpha (1×18×18) and mu (18).

Full/holdout separation: PASS.
- The output tag and checkpoint fingerprint include the mode, so files cannot collide.
- Holdout uses 11,323 of 34,838 alarms, all before day 120. Full uses all 34,838.
- Full and holdout F1 values are reported in separate tables and never mixed.

## G1b: pre-registered THP parameter grid on 18V (written 2026-10-16 19:45, before any run)
- Purpose: map how far the published F1 = 0.5765 on 18V_55N_Wireless can be reproduced with the public gcastle 1.0.4 TTPM implementation. The original configuration is not documented, so we report every configuration in the grid and select none.
- Mode: `full`, all 34,838 alarms. No topology is shipped for 18V, so max_hop = 0. epsilon = 1 (default); max_iter = 20.
- Grid: penalty ∈ {BIC, AIC} × delta ∈ {0.01, 0.1, 1.0}, giving 6 runs. BIC/0.1 is the already-reported default (F1 0.3371); it is re-run inside the grid for completeness.
- Reported for every cell: edges, TP, precision, recall, F1, runtime and the settings log. No cell is dropped.
- Interpretation rule:
  - If no cell reaches 0.5765, we report "not reproduced with the public implementation in this grid", plus the best cell, marked as a post hoc maximum.
  - If a cell reaches it, we report that cell, still showing the whole grid.
- THP_LEARN.py now accepts an optional penalty argument. BIC remains the default, so earlier tags, fingerprints and the equivalence test are unchanged.

## G1b result and amendment G1c (written 2026-10-16 20:25, after the grid finished, before any extended run)
- G1b result (all 6 cells reported). Every cell gives 20 edges, 15 TP, precision 0.75, recall 0.217, F1 0.3371.
  - The graphs are not all identical: they fall into two groups by delta.
  - In every cell the checkpoint shows next_iter = 20 and done = False. The hill climb stopped at gcastle's default max_iter = 20 cap, not at convergence.
  - The per-iteration graphs show exactly one edge added per outer iteration (1, 2, …, 20). The candidate list is built from the edge matrix at the start of the iteration, so effectively one change is kept per iteration.
  - So max_iter = 20 caps the graph at 20 edges, and recall at about 20/69 on 18V. This is a sufficient explanation for F1 0.337 against the published 0.5765. That the published run used more iterations remains a hypothesis.
- Amendment G1c. It is motivated by the diagnosed truncation, not by any F1 value:
  - Extend the default cell (BIC, delta 0.1) and AIC/delta 0.1 from their iteration-20 checkpoints with max_iter = 300, until the climb converges (done = True) or the cap is reached.
  - The search path does not depend on max_iter, so extending from the checkpoint is the same search as running from scratch with a larger cap. TEST_THP_EQUIV is re-run after the change.
  - Every iteration's graph is saved, so F1 and SHD can be reported as a function of iteration (edge count) instead of one selected number.
  - The 18V holdout graph used in Layer 2 was also capped at 20 edges. A converged holdout graph is learned the same way and reported separately. The capped result is kept and labelled as such.
- Implementation: the THP_LEARN fingerprint no longer includes max_iter. Checkpoints written earlier with max_iter = 20 are accepted as the same search. Logs now record `converged` and `iterations_run`.

## G1c results (2026-10-16 21:10)
- Tests:
  - TEST_THP_EXTEND: PASS. Scratch(max_iter 26) equals capped(20) followed by extended(26), bitwise.
  - Penalty: AIC writes only *_AIC files, and its penalised score differs from BIC's.
  - TEST_THP_EQUIV re-run after the fingerprint change: PASS.
- Full data, delta 0.1. Both runs converged by themselves, well below the max_iter = 300 cap:
  - BIC: 51 edges, TP 37, precision 0.726, recall 0.536, F1 0.6167, SHD 37 (9 reversed), 52 iterations.
  - AIC: 61 edges, TP 40, precision 0.656, recall 0.580, F1 0.6154, SHD 40 (10 reversed), 62 iterations.
  - The two paths are identical through iteration 51. BIC then stops; AIC adds 10 more edges, 3 of them correct.
- Path checks:
  - No edge is ever removed. Each step adds exactly one edge; the last step is the convergence step and adds none.
  - Of the 31 edges BIC added after iteration 20: 22 correct, 7 reversed, 2 wrong.
- Three values, each with its own status:
  - (a) Truncated baseline at iteration 20: F1 0.3371.
  - (b) Post hoc oracle-selected maximum: F1 0.6325 at iteration 48 (48 edges). Chosen with the expert DAG, so it is not a model result.
  - (c) Converged final graph, the main THP result: BIC 0.6167 and AIC 0.6154.
  - The published 0.5765 is first exceeded at iteration 41. Under this reconstructed configuration, the converged result matches and exceeds the published value numerically. This is not an exact reproduction: the original configuration is unknown.
- Holdout (18V, first 120 days, BIC, delta 0.1): converged after 40 iterations with 38 edges, TP 28, F1 0.5234, SHD 46.
  - One step (iteration 38) replaced an edge rather than adding one.
  - Layer 2 root selection with this graph: any-root accuracy 0.607, root-level macro recall 0.415 (capped graph: 0.544 / 0.348).
  - Better graph recovery improved THP root selection, but it stays far below the learned global type prior (0.958 / 0.513) and the T6 episode-precedence rule (0.837 / 0.431).
- Limitation: likelihood was not saved per iteration (only the final state). The likelihood-versus-F1 path cannot be drawn from these runs without re-running with per-iteration likelihood logging.

## Package 10 results: microwave holdout THP converged (2026-10-17)
- Runs: 24V and 25V, holdout (first 3 days), hop 1, delta 0.1, BIC, max_iter 300. Both converged by themselves (24V after 80 iterations, 25V after 71), far below the cap. Protocol frozen; no new parameter, baseline or model.
- Run note: one chunk ended on a timeout, and the chunk script wrongly marked it as finished (it treated any non-empty last log line as completion). This was caught by checking the checkpoint `done` flag. The false result files were deleted and never used. The script now requires `"converged": true`.
- Checks (PKG10_ANALYSIS.py, from saved graphs):
  - SHD self-test PASS.
  - The ID mapping sha256 matches each log.
  - The last saved iteration equals the final graph, and the saved graph reproduces the logged edges and TP.
  - Microwave paths are monotone: one edge added per step, none removed.
  - 18V holdout is not strictly monotone: the known replacement step at iteration 38.
- Graph recovery at the learner's own stopping point (holdout, the main result):
  - 18V: 38 edges, TP 28, F1 0.5234, SHD 46 (5 reversed). At iteration 20: F1 0.3371.
  - 24V: 79 edges, TP 38, F1 0.3519, SHD 127 (13 reversed). At iteration 20: F1 0.1656.
  - 25V: 70 edges, TP 29, F1 0.2661, SHD 138 (22 reversed). At iteration 20: F1 0.1667.
  - The post hoc oracle maximum equals the final graph on 18V and 24V. On 25V it is 0.2698 at iteration 67 (diagnostic only).
  - The truncation effect replicates on both microwave networks: converged F1 is 2.1x (24V) and 1.6x (25V) the iteration-20 value.
  - Published full-data F1 values are not compared here: holdout uses half of the data. Only full-mode runs would be comparable.
- E1 root selection with converged holdout graphs. Frozen manifests, re-generated files byte-identical. Values are any-root / root-level macro recall:
  - 24V: THP 0.604 / 0.361. Iteration-20 graph: 0.633 / 0.363. Global type prior 0.683 / 0.393. Most frequent type 0.815 / 0.186. Earliest 0.546 / 0.324.
  - 25V: THP 0.544 / 0.440. Iteration-20 graph: 0.429 / 0.340. Global type prior 0.393 / 0.260. Most frequent type 0.584 / 0.181. Earliest 0.417 / 0.283.
  - Better graph F1 did not improve root selection on 24V. It did improve it on 25V and 18V.
  - On 25V, THP has the highest root-level macro recall of all learnable methods.
- Edge level (exploratory, not pre-registered; PKG10_EDGE_LEVEL.md). Compares the expert-edge forward share (cause alarm first, training episodes) with THP final status:
  - Found edges have a higher forward share than missed or reversed edges in every network: median 0.78 vs 0.48 (18V), 0.67 vs 0.44 (24V), 0.68 vs 0.44 (25V). Mann-Whitney p ≤ 0.0011.
  - Reversed edges have a forward share below 0.5 in all three networks: THP follows the observed order even when it contradicts the expert direction.
  - Among found edges, earlier discovery goes with a higher forward share: Spearman −0.61 (18V), −0.27 (24V), −0.20 (25V).
  - The pooled test ignores clustering by network and is descriptive only.

## Exploratory diagnostic after package 10 (2026-10-24; not pre-registered, motivates method choice only)
- Scope: expert edges with ≥ 20 untied co-occurrences in training episodes (PKG10_EDGE_LEVEL.csv). Binomial test p < 0.01 per edge, uncorrected.
- Counts of edges with significantly forward / reversed / non-significant order:
  - 18V: 17 / 2 / 20.
  - 24V: 22 / 24 / 27.
  - 25V: 31 / 27 / 47.
  - The microwave "chance-level" aggregate is mostly a mix of consistently forward and consistently reversed edges, not random order.
- Type-earliness model: logit(forward_share_ce) = a + b_c − b_e, weighted least squares, leave-one-edge-out.
  - Sign of held-out edge order predicted: 18V 0.744 (permutation null 0.634, p = 0.08); 24V 0.712 (null 0.475, p = 0.005); 25V 0.838 (null 0.486, p = 0.005).
  - Reversed-order edges predicted as reversed: 24V 26 of 39; 25V 39 of 48.
- Reading: on microwave, observed order is largely a consistent alarm-type-level effect that contradicts the expert direction on many edges. From order alone, a per-type reporting offset and a wrong expert direction cannot be told apart. This is the identifiability question for the planned method.

## Pre-registration G2: cumulant (NPHC) check (written 2026-10-24, before any NPHC result on Huawei data)
- Question: does an order-free, shift-robust estimator (NPHC, Achab et al. JMLR 2018; shift invariance per Trouleau et al. ICML 2021) already recover the microwave expert edges and their direction? If yes, the planned offset/order-reliability method loses its motivation.
- Implementation: own numpy/jax implementation (tick does not run on Python 3.13). It must first pass a synthetic test: simulated exponential-kernel Hawkes with known G, with and without constant per-dimension shifts. Pass = correct top-k edges and correct direction on the true edges in both cases.
- Data: the same training periods as the holdout THP runs (18V < 120 days; 24V/25V < 3 days). Alarms are pooled per alarm type over all devices (network-level process; NPHC has no topology).
- Settings: integration support H = 300 s (primary), with sensitivity runs at H = 60 s and 900 s. No tuning against the expert DAG.
- Scores: off-diagonal integrated kernel G_ij ranks the directed edges.
  - F1 at k = THP converged holdout edge count (18V 38, 24V 79, 25V 70).
  - F1 at k = number of expert edges.
  - AUPRC.
  - Direction accuracy on expert edges: P(G_ce > G_ec), overall and on edges with significantly reversed observed order (PKG10 exploratory diagnostic: 24V 24 edges, 25V 27).
- Decision rule (primary H only):
  - "NPHC already solves the microwave case" if on BOTH 24V and 25V: F1@k_THP ≥ THP holdout F1 + 0.05, AND direction accuracy on the significantly-reversed-order edges ≥ 0.60.
  - Otherwise the method direction stays motivated.
  - Either way, NPHC becomes a mandatory baseline.

## G2 results (2026-10-24)
- Implementation gate TEST_NPHC_SYNTH.py: PASS. On a 4-type simulation with true edges 0→1, 1→2, 0→3, the top-3 edges and every direction were correct both without and with a constant shift that reverses the observed order (cause-first share 0.37).
- Huawei results (primary H = 300 s): NPHC F1 at k_THP vs THP holdout F1, then AUPRC vs prevalence, then direction accuracy on expert edges (all / significantly-reversed-order edges):
  - 18V: 0.206 vs 0.523; AUPRC 0.254 vs 0.225; direction 0.54.
  - 24V: 0.130 vs 0.352; AUPRC 0.232 vs 0.248; direction 0.52 / 0.54.
  - 25V: 0.202 vs 0.266; AUPRC 0.278 vs 0.247; direction 0.47 / 0.56.
  - Sensitivity: the best single value is 24V at H = 60 s (F1 0.278, reversed-order direction 0.71). It does not enter the decision.
- Pre-registered decision: NPHC does NOT solve the microwave case; the method direction stays motivated.
- Caveat for the paper: pooling all devices into one process per type discards topology. NPHC is therefore a weak, network-level baseline. A topology-aware cumulant estimator is untested and belongs to the method design space, not to this check.

## Pre-registration G3: hop-differenced direction test (written 2026-10-27, before computing any hop-lag statistic)
- Motivation:
  - Model: observed time = physical time + per-type reporting offset o_type + noise.
  - For an edge c→e with propagation delay Δ(h) at hop distance h, the expected observed lag is Δ(h) + o_e − o_c.
  - The difference of lags between hop 1 and hop 0, Δ(1) − Δ(0), does not contain the offsets.
  - If propagation delay grows with hop distance, its sign identifies the direction even when raw order is reversed by offsets.
  - This is the candidate identification source for Theorem 2.
- Data:
  - 24V and 25V (18V has no topology).
  - Primary: training period (< 3 days), the same as the holdout THP and the PKG10 diagnostic.
  - Replication: test period (days 3 to 6).
- Pairing:
  - For each event of type c on device u, and for hop h ∈ {0, 1, 2}, take the event of type e on any device at exactly hop h from u that is nearest in absolute time, within W = 300 s.
  - Hop 0 means the same device. Hop distance is the shortest path in Topology.npy.
  - Lag = t_e − t_c.
- Statistic per expert edge: D_ce = median lag(h = 1) − median lag(h = 0). It requires ≥ 20 lags at each of the two hops. The secondary statistic is D2 = median lag(h = 2) − median lag(h = 0).
- Direction call: c→e if D > 0, e→c if D < 0. If D = 0 the edge abstains and counts 0.5 in accuracy; the abstention rate is reported.
- Raw-order comparator: sign of median lag(h = 0); 0 also counts 0.5.
- Evaluation sets, all against the expert direction (the method never sees the DAG):
  - (a) all eligible expert edges;
  - (b) edges with significantly reversed observed order (PKG10 diagnostic list);
  - (c) edges with significantly forward order.
- Decision (primary period): hop differencing is a usable identification source if, on BOTH 24V and 25V:
  - accuracy on (b) ≥ 0.65, AND
  - accuracy on (a) ≥ the raw-order accuracy on (a).
  - Otherwise NO-GO for hop differencing; other identification sources are tried next. Those are positive-delay constraints and transitivity.
- Interpretation link: if hop differencing agrees with the expert direction on (b), the "per-type reporting offset" explanation is supported over "the expert DAG direction is wrong" for those edges.

## G3 results (2026-10-27)
- Pre-registered decision: NO-GO for hop differencing.
- Training period, hop-differenced vs raw-order direction accuracy:
  - 24V: all edges 0.44 vs 0.52 (n 50); reversed-order edges 0.29 vs 0.38 (n 12).
  - 25V: all edges 0.57 vs 0.42 (n 78); reversed-order edges 0.63 vs 0.20 (n 20).
- Test-period replication on reversed-order edges: 24V 0.50, 25V 0.64.
- Reading: there is a partial signal on 25V only (it corrects many reversed-order edges and replicates), and none on 24V. The monotone hop-delay assumption does not hold generally. About 20% of edges abstain (equal medians at 1-s resolution).
- Hop differencing is dropped as the main identification source. It may remain a secondary feature.

## Pre-registration G4: topology-aware (ego-network) NPHC (written 2026-10-27, before any G4 result)
- Idea: G2 pooled all devices into one process, which mixes unrelated devices. Here each device u's 1-hop ego network (u plus its neighbors) is treated as one realization of a K-dimensional process: events of each type on those devices are pooled.
- Estimation:
  - Λ, C and Kc are estimated per ego network (same estimators as NPHC.py, same H) and averaged across ego networks, weighted equally per ego.
  - One NPHC fit is made on the averaged cumulants.
  - The estimator is order-free and, by the cumulant argument, insensitive to constant per-type offsets.
- Variant (secondary): hop-0 realizations (each device alone).
- Data, H, metrics and baselines are as in G2: training period, H = 300 s primary, 60 s and 900 s sensitivity, F1 at k_THP, AUPRC, direction accuracy.
- Decision (primary H, ego variant, both 24V and 25V): G4 is the method core candidate if:
  - F1@k_THP ≥ THP holdout F1, AND
  - direction accuracy on the significantly-reversed-order edges ≥ 0.60.
  - Otherwise NO-GO for this estimator in this form.

## G4 results (2026-10-27)
- Pre-registered decision: NO-GO.
- Ego-network NPHC at H = 300 s (F1@k_THP vs THP F1; reversed-order direction accuracy):
  - 24V: F1 0.241 vs 0.352; reversed-order direction 0.67.
  - 25V: F1 0.119 vs 0.266; reversed-order direction 0.52.
- AUPRC is close to the edge prevalence for all variants (0.23–0.30 vs 0.25).
- Summary across G2–G4: four estimator families have been tested on the microwave training periods, and none recovers the expert graph better than converged THP:
  - order-based THP;
  - pooled order-free cumulants;
  - ego/device order-free cumulants;
  - hop-differenced lags.
  - None identifies the expert direction on reversed-order edges consistently across both networks.

## Pre-registration G5: offset-aware topological Hawkes (OTH) (written 2026-11-04, before any G5 result)
- Model:
  - Intensity of type i on device u:
    λ_iu(t) = μ_i + Σ_j α_ij Σ_{events m of type j on devices v with hop(u,v) ≤ 1, t_m < t} β exp(−β (t − t_m)).
  - Observed times are t_obs = t + o_type, with one reporting offset per alarm type (Σ o = 0, |o| ≤ 60 s).
- Estimation:
  - Penalised log-likelihood maximised jointly over μ ≥ 0, α ≥ 0 and o.
  - The order indicator is smoothed (sigmoid width γ = 1 s), as in Trouleau et al. 2019.
  - The compensator is computed in closed form, ignoring window-edge effects.
  - Penalty: L1 on α.
  - Fixed settings: β = 1/60 s⁻¹, L1 weight λ = 1e-3 × (number of events), Adam with 3000 steps, pairs within 600 s only.
  - 18V uses hop 0 only (it has no topology).
  - Edges are scored by α_ec, the effect of the cause type c on the effect type e.
- Ablation: the same model with o ≡ 0 (no offsets).
- Implementation gate: a synthetic topological Hawkes on a random 200-device graph, with true per-type offsets that reverse the observed order on at least one true edge.
  - It passes if OTH recovers the true edges (top-k = true set) and their directions.
  - The no-offset ablation is reported, but it is not required to fail.
- Data: the training periods (as in G2–G4). Metrics as in G2: F1 at k_THP, AUPRC, direction accuracy overall and on the significantly-reversed-order edges.
- Decision (both 24V and 25V): OTH becomes the method core if:
  - F1@k_THP ≥ THP holdout F1, AND
  - reversed-order direction accuracy ≥ 0.60, AND
  - it does at least as well as its own no-offset ablation on reversed-order direction.
  - Otherwise NO-GO: the paper proceeds as an identifiability-limits paper, with OTH reported as a fifth negative test.

## G5 results (2026-11-04)
- Implementation gate TEST_OTH_SYNTH.py: PASS.
  - Offsets recovered as (+26.4, −31.3) vs true (+30, −30); top-5 edges and all directions correct, although observed order on edge 0→1 was reversed (cause first 0.34).
  - The no-offset ablation also got the synthetic directions right (branching asymmetry).
- Huawei, training periods (OTH vs no-offset ablation; F1@k_THP; reversed-order direction):
  - 18V: F1 0.336 vs 0.355; reversed-order direction 0.50 vs 0.50 (n = 2).
  - 24V: F1 0.278 vs 0.269; reversed-order direction 0.67 vs 0.67.
  - 25V: F1 0.174 vs 0.202; reversed-order direction 0.56 vs 0.41.
  - THP: 0.523 / 0.352 / 0.266.
- Learned offset ranges: 38 s (24V) and 44 s (25V). The offsets improve the penalised likelihood on every network.
- Pre-registered decision: NO-GO.
- Per the G5 rule, the paper proceeds as an identifiability-limits paper; OTH is reported as the fifth negative test.
- Observation: offsets raise reversed-order direction accuracy on 25V (0.41 → 0.56), but not to the threshold, and graph F1 stays below THP.

## Theory draft v0 (2026-11-04)
- File: paper/THEORY_v0.tex / .pdf. Numerical checks: THEORY_CHECKS.py → THEORY_CHECKS.md, all PASS.
- Contents:
  - Theorem 1: timing non-identifiability; exact construction G → Gᵀ with offsets o + Mτ.
  - Proposition 1: two-type threshold; reversal admissible iff sup Δ ≤ 4B.
  - Proposition 2: the structural-root label is a function of the type set.
  - Proposition 3: F1 bound under an iteration cap.
- Empirical anchor: on 18V the median |lag| (353 s) exceeds 4B̂ (183 s); on 24V and 25V it does not (45 vs 77 s, 42 vs 89 s).
  - B̂ comes from the OTH offsets; this is an estimate and the median stands in for the supremum. The anchor is illustrative, not a test.

## Pre-registration G6: Certified Orientation Test (COT) (written 2026-11-04, before any G6 result)
- Basis (Theorem 1 / Proposition 1):
  - Suppose offsets satisfy |o| ≤ B and timestamp noise satisfies |ε_e − ε_c| ≤ η.
  - If the true relation is e→c (or there is no relation), causally paired lags t_e − t_c never exceed 2B + η.
  - So excess lag mass above 2B + η, beyond background co-occurrence, certifies c→e. Symmetrically, mass below −(2B + η) certifies e→c.
- Test for a type pair {c, e}:
  - Lags: for each c event, the nearest e event on the same device within W = 300 s (hop 0 for all networks).
  - Background: 20 circular shifts of each device's e-sequence by U[3600 s, T − 3600 s]; the mean count is the null expectation.
  - Statistic: N⁺ = #lags > 2B + η, compared with the null mean m⁺ by a one-sided Poisson test; likewise N⁻ for lags < −(2B + η).
  - Benjamini–Hochberg at q = 0.05 across all 2 × |E| tests per network and B.
  - Call: c→e if only the + side is significant; e→c if only the − side is; "undetermined" otherwise.
- Settings: η = 1 s (1-s timestamp resolution). B ∈ {0, 5, 10, 20, 30, 45, 60} s. Training periods, expert edges.
- Metrics per network and B:
  - certified share of expert edges;
  - precision of certified directions against the expert direction;
  - naive order-rule precision on all edges for comparison (sign of median lag; ties count 0.5).
- Pre-stated expectations:
  - (E1) Certified precision ≥ naive precision for every B > 0 on every network.
  - (E2) On the microwave networks, the certified share falls faster with B than on 18V.
- Success criterion (method claim): at B = B̂ (OTH half-range: 18V 46 s, 24V 19 s, 25V 22 s), certified precision ≥ 0.80 with ≥ 5 certified edges on every network, AND E1 holds.
  - If it fails, COT is reported as a diagnostic only.

## G6 results (2026-11-04)
- Pre-registered success criterion NOT MET; COT is reported as a diagnostic only.
- At B nearest B̂, certified precision was 0.36 (18V, B = 45, 11 edges), 0.37 (24V, B = 20, 35 edges) and 0.26 (25V, B = 20, 31 edges).
- Naive order precision was 0.68, 0.44 and 0.42. E1 is false.
- Many pairs show significant excess on BOTH tails: 18V 30, 24V 31 and 25V 55 of the edges at the B nearest B̂ (counts in G6_COT.md).
- Reading:
  - The test's premise fails on real logs. Nearest-event lags beyond 2B are dominated by bursty, recurrent alarms and neighbouring incidents, not by the causal pairing.
  - The circular-shift null removes burstiness, so it is anti-conservative.
  - Lesson for the theory section: Proposition 1 is about causally paired lags. Pairing itself is not identified from logs with repeated alarms.

## Pre-registration G7: synthetic power analysis (written 2026-11-04, before any G7 result)
- Question: is the microwave failure explained by sample size (3 days), or by model mismatch (real logs are not a topological Hawkes on the expert DAG)?
- Generator (OTH.simulate):
  - The REAL expert DAG and REAL Topology of 24V and 25V.
  - α_ec = 0.3 / (outdeg_c × mean neighbourhood size), so the branching ratio is below 1.
  - Exponential delays with mean 40 s, and per-type offsets drawn U[−B̂, B̂] (B̂ = 19 s and 22 s).
  - μ is set so the simulated 3-day event count is within ±30% of the real training count.
- Durations: 3 days (as real) and 12 days. Two seeds each.
- Estimators: OTH with offsets and the no-offset ablation, the same fixed settings as G5. THP is not run (cost).
- Metrics: F1 at k = |E|; direction accuracy on true edges; direction accuracy on true edges whose OBSERVED order is reversed by the offsets.
- Decision (3-day runs, mean over seeds, both networks):
  - If OTH F1 ≥ 0.60 → "sample size is not the explanation; model mismatch".
  - If OTH F1 < 0.40 at 3 days but ≥ 0.60 at 12 days → "sample size".
  - Otherwise "inconclusive".

## G7 results (2026-11-04)
- Pre-registered decision: sample size is NOT the explanation; the cause is model mismatch.
- Setup: real expert DAG and real topology; synthetic event counts within 2% of the real 3-day counts.
- OTH F1 at k = |E| (mean of two seeds):
  - 24V: 0.953 at 3 days, 0.967 at 12 days.
  - 25V: 0.916 at 3 days, 0.966 at 12 days.
  - Compare real data: OTH 0.28 / 0.17, and THP 0.35 / 0.27.
- Offsets matter in synthetic data:
  - On true edges whose observed order is reversed, OTH with offsets is correct in every run (1.00).
  - The no-offset ablation drops to 0.44–0.89 in 4 of the 8 runs (equal at 1.00 in the other 4).
  - The F1 gain from offsets is +0.02 to +0.08.
- Reading:
  - Three days of data at the real event volume are enough for a topological Hawkes on the expert DAG to be recovered almost perfectly, including the order-reversed edges.
  - The real microwave logs are therefore far from that model: the expert DAG is not the generating structure in a Hawkes-recoverable form, or the generating process is not Hawkes-like.
  - This separates "identifiability/model mismatch" from "too little data" for the paper.

## Audit of package 13 — responses (2026-11-04)
- Proposition 3 F1 bound: the auditor is correct. The general bound is 2·min(m,|E|)/(min(m,|E|)+|E|). It is fixed in THEORY_v1. Values for m = 20 < |E| are unchanged.
- OTH offset constraint: the auditor is correct.
  - v0 applied tanh and then centred, so the stated |o| ≤ 60 s was not guaranteed.
  - The likelihood depends only on offset differences (a gauge), so v1 constrains the raw parameters (|o_raw| ≤ 60 s, pairwise differences ≤ 120 s) and centres only for reporting.
  - The synthetic gate is unchanged (identical output).
  - G5 values are unaffected for the same reason. Their saved centred offsets have max |o| of 59.6 / 30.7 / 25.1 s.
- Compensator approximation and pair window: the auditor is correct that they were untested. Sensitivity run G5s is registered below.
- G7 wording: the auditor is correct; the decision label overstated the result. The G7 generator is model-matched (OTH's own model class).
  - Corrected reading: "under a model-matched simulation with the real DAG, topology and event volume, 3 days suffice for near-perfect recovery. So data volume ALONE does not explain the real-data gap."
  - Which mismatch explains the gap is not identified by G7. G8 is registered below to probe it.
  - Two seeds are too few; G8 uses 3 per condition.
- The raw data was missing from the package: the Huawei gcastle-hub datasets are MIT-licensed. Package 14 will include the three Alarm/DAG/Topology sets with the LICENSE and sha256 manifest.

## Pre-registration G5s: OTH sensitivity (written before running)
- 24V and 25V, offsets on, the same settings as G5 except: (a) exact compensator; (b) pair window 900 s; (c) both together.
- Claim to check: the G5 conclusion (NO-GO; F1 below THP) holds if every variant keeps F1@k_THP below THP F1.
- The change in F1 is reported.

## Pre-registration G8: which misspecification explains the real-data gap? (descriptive; written before running)
- Base: the G7 generator (real DAG and topology, real 3-day volume, exponential delays with mean 40 s, offsets U[−B̂, B̂]), 3 days, seeds 0–2, OTH with offsets.
- One factor changed at a time:
  1. wrongDAG — the generator uses a perturbed DAG: 30% of expert edges reversed and 30% replaced by random non-edges. Evaluation is against the expert DAG.
  2. bursty — root rates multiplied by a lognormal factor (σ = 1.5) that is constant over 1-hour blocks and shared by all types (non-stationary background).
  3. kernel — lognormal delays with median 40 s and σ = 1.5 (heavy tail) instead of exponential.
  4. res1s — observed timestamps floored to 1 s, as in the real data.
  5. repeats — every event is re-raised Poisson(3) times on the same device, at U[0, 600] s later (repeated alarms).
- Metrics: F1 at k = |E|; direction accuracy on observed-order-reversed true edges.
- Reading rule: a factor "can explain the gap" if its mean F1 ≤ 0.40 on both networks (the real OTH and THP values are 0.17–0.35). Factors that keep F1 ≥ 0.80 are "not sufficient alone".

## G5s and G8 results (2026-11-05)
- G5s: the G5 conclusion holds.
  - The exact compensator, the 900 s window and both together leave OTH F1 at 0.278 (24V) and 0.174–0.183 (25V), all below THP.
  - The compensator approximation and pair truncation do not drive the G5 result.
- G8: mean OTH F1 at k = |E|, 3 seeds, 3 days (24V / 25V):

| condition | 24V | 25V |
|---|---|---|
| base | 0.929 | 0.932 |
| res1s | 0.903 | 0.950 |
| kernel | 0.946 | 0.930 |
| bursty | 0.898 | 0.876 |
| repeats | 0.764 | 0.655 |
| wrongDAG | 0.426 | 0.419 |

- Pre-registered reading:
  - No single factor reaches ≤ 0.40 on both networks.
  - Not sufficient alone: base, 1-s resolution, heavy-tailed kernel and bursty background.
  - The largest single effects are a 60%-perturbed generating DAG (F1 ≈ 0.42, close to the real 0.17–0.35) and repeated alarms (0.66–0.76).
- Interpretation (not a test): the real-data gap is most consistent with a mismatch between the expert DAG and the generating structure, possibly combined with repeated alarms. A combined condition was NOT pre-registered here; it would be G8b.

## Pre-registration G8b: DAG mismatch dose–response, alone and combined with repeated alarms (written 2026-11-05, before running)
- Generator: the G8 base generator. The DAG perturbation level p ∈ {0.15, 0.30, 0.45}: a fraction p of expert edges is reversed and another fraction p is replaced by random non-edges. Evaluation is always against the expert DAG.
- Conditions: perturbation alone, and perturbation + repeats (the G8 "repeats" mechanism). 5 seeds each (seeds 200–204). Both microwave networks. OTH with offsets, the same fixed settings.
- Reading rule (descriptive):
  - Report mean F1 ± sd per condition.
  - The real-data gap is "reproduced" by a condition if its mean F1 falls within the range of the real OTH and THP values for that network (24V 0.28–0.35; 25V 0.17–0.27).
  - Report the smallest p at which this happens, alone and with repeats.
  - No claim is made that the real DAG has this level of error; this only shows what level of mismatch would suffice.

## Pre-registration G9: OTH with data-driven settings (written 2026-11-05, before running)
- Motivation: G5 used fixed β = 1/60 s⁻¹ and λ = 1e-3 for every network, although the median lags differ by 8×: 18V ≈ 350 s, microwave ≈ 45 s. Kernel scale and sparsity are model-selection choices. They must be made without the expert DAG.
- Selection:
  - Grid β ∈ {1/30, 1/60, 1/120, 1/300} s⁻¹ × λ ∈ {1e-4, 1e-3, 1e-2}; pair window = max(600, 4/β) s; offsets on; exact compensator.
  - Fit on the training period. Choose the cell with the lowest held-out per-event NLL on the test period (OTH.heldout_nll, same model, no penalty).
  - The expert DAG is not used for selection.
- Evaluation of the selected cell: F1 at k_THP, AUPRC, direction accuracy overall and on reversed-order edges (the G5 metrics). F1 is also reported for every cell, for transparency only.
- Decision: OTH-selected is a real-data method claim if its F1@k_THP ≥ THP holdout F1 on at least 2 of the 3 networks. Otherwise OTH remains a synthetic-validated method with a reported real-data gap.

## G8b results (2026-11-05)
- Mean OTH F1 at k = |E|, 5 seeds (perturbation alone / with repeated alarms):
  - 24V: p = 0.15: 0.70 / 0.60; p = 0.30: 0.42 / 0.39; p = 0.45: 0.14 / 0.16.
  - 25V: p = 0.15: 0.68 / 0.57; p = 0.30: 0.43 / 0.40; p = 0.45: 0.16 / 0.18.
  - Standard deviations are ≤ 0.03.
- Pre-registered reading: the real range is hit only by 25V with p = 0.45 + repeats. Otherwise the real values (24V 0.28–0.35; 25V 0.17–0.27) fall BETWEEN p = 0.30 and p = 0.45 on this coarse grid.
- Interpretation: F1 decreases monotonically with the DAG mismatch. Matching the real performance requires a mismatch between the expert DAG and the generating structure of roughly 30–45% reversed plus 30–45% replaced edges. Repeated alarms add a small further loss.
- This is a statement about what WOULD suffice under the OTH generator. It is not an estimate of the real DAG error.
- Run note: the first G9 launch waited forever, because `pgrep -f` matched its own command line. It was killed before any G9 fit started. G9 was relaunched directly with resume support.

## G9 results (2026-11-05)
Grid: beta^-1 in {30, 60, 120, 300} s x l1 in {1e-4, 1e-3, 1e-2} = 12 cells per network, 36 total (all completed, exit 0).
Selection by held-out NLL on the test period (no DAG used).
Selected cells, F1@k_THP vs converged THP: 18V 0.336 vs 0.523; 24V 0.315 vs 0.352; 25V 0.165 vs 0.266.
Pre-registered decision: OTH >= THP on 0/3 networks -> **NO-GO, no real-data method claim.**
Oracle check (best cell chosen with the DAG, transparency only): 18V 0.374, 24V 0.315, 25V 0.229, still below THP on all three.
So the negative result does not depend on the selection rule.
Consequence: the paper is written as an identifiability-limits and benchmark-validity paper; OTH is reported as a method validated on model-matched synthetic data (G7, G8, G8b), with its real-data shortfall reported in full.

## Response to auditor package A2_STRIC_v4_FINAL (2026-11-05)
Accepted and fixed:
1. Theorem 1 overstated the class: the reversed model lies in M_{ML}(G^T), L = max edge span of tau, not necessarily in M_M(G^T).
   Statement and proof corrected in paper/THEORY_v2.tex and paper/main.tex (indistinguishable within any class with delay bound >= ML, and in the unbounded class).
2. G5_offsets_*.npy and G5_alpha_*.npy were missing from package 14, so THEORY_CHECKS check 3 was not reproducible.
   They are plain float arrays (load with allow_pickle=False) and go into package 15.
3. G8 wrongDAG: the auditor's independent rerun (3 seeds x 2 networks) scores OTH against the generating graph Dg: F1 0.998 (24V), 0.998 (25V);
   against the expert reference D: 0.426 / 0.419, equal to the Dg-D overlap 0.423 / 0.421.
   Note: scoring against D was the intended design of G8 (it asks what F1 the expert reference would report under a wrong reference), not an error;
   the rerun is accepted as a confirmation that OTH recovers the generating graph and that F1 against D equals the reference overlap.
   Formalised as Proposition (reference ceiling), checked numerically on 20,000 random graph triples.
Not adopted: STRIC v4 root-set prototype (the auditor's own verdict is NO-GO; Huawei data have no incident root labels on which it could be evaluated).

## Pre-registration G8c: reference-ceiling check (written 2026-11-05, before running)
- Same simulator, seeds and fits as G8b; additionally score OTH against the generating graph Dg and record overlap(Dg, D).
- Expected under the reference-ceiling proposition: F1 vs Dg high (>= 0.9 on alone conditions) while F1 vs D tracks the overlap; |F1(D) - F1(Dg)| <= 1 - overlap holds in every run (a theorem, so this is an implementation check).
- Purpose: own replication of the auditor's G8 rerun, extended to the dose-response. Descriptive; no method claim depends on it.

## Pre-registration G10: external baselines (written 2026-11-05, before any baseline result)
Purpose: the reference row of the real-data table must be the strongest available baseline, not only THP.
Baselines:
1. SHP (Qiao et al., IJCAI 2023), official code github.com/DMIRLAB-Group/SHP, commit ab5523b6c93e441b1b3303723a09f4730e1f9836.
   - Used unmodified except: networkx>=3 rename (from_numpy_matrix -> from_numpy_array); the module-level import of the tick data generator is skipped (tick does not run on Python 3.13; the generator is not used).
   - The repository has no licence file: the code is run locally for comparison and is NOT redistributed in any package; we cite the commit.
   - Input as in the authors' real-data script: seq_id = device_id, event_type = alarm_id, time_stamp = start_timestamp; no topology (SHP has none).
   - Hyper-parameters fixed to the authors' real-data script: decay 0.22, reg 0.3, BIC, hill climbing. Time interval: primary 5 s; sensitivity 1 s and 20 s (reported, not used for the decision).
   - Data: the same training periods as converged THP (18V < 120 days; 24V/25V < 3 days).
2. PTR: order-and-co-occurrence rule reimplemented from the text of Huawei patent CN109905270B.
   - The patent's formulas (1)-(3) are images we could not read; we implement the rule as described in the text, and say so in the paper.
   - Windows of 300 s per device. Temporal coefficient T(a,b) = share of windows containing both a and b in which the first a precedes the first b (ties count 1/2).
   - Weight W(a,b) = Pearson correlation of per-(device, window) counts of a and b. No expert prior (alpha = 0).
   - Edge a->b valid if T(a,b) > 0.5 and W(a,b) > 0 (the patent's preferred thresholds). Ranking score for F1@k: W(a,b) on valid pairs.
Metrics: F1 of the method's own output graph; F1 at k_THP (top-k by the method's score; if fewer than k edges are scored positive, the positive set is used); direction accuracy on expert edges overall and on the significantly-reversed-order edges (PKG10 list).
Decision rule: descriptive. For each network the baseline with the highest F1@k_THP becomes the reference row; the G2-G9 conclusions are restated against it. If any baseline beats every order-robust estimator by more than THP does, this is stated.

## G8c results (2026-11-05)
- 60 runs (2 networks x 3 p x repeats on/off x 5 seeds), exit 0. Table in G8c_REFCEIL.md.
- Without repeats: F1 vs generating graph Dg 0.926-1.000 (means 0.96-1.00); |F1 vs D - overlap| <= 0.047.
- With repeats: F1 vs Dg 0.764-0.949; |F1 vs D - overlap| <= 0.155.
- Reference-ceiling bound |F1(D) - F1(Dg)| <= 1 - overlap held in all 60 runs (implementation check of a theorem).
- Confirms the auditor's 3-seed rerun and extends it to the dose-response.

## G10 results (2026-11-05; all 9 SHP runs complete)
- PTR (patent rule) F1@k_THP / own F1: 18V 0.364/0.364; 24V 0.287/0.325; 25V 0.183/0.214. Direction on reversed-order edges: 24V 0.125, 25V 0.037.
- SHP primary (dt 5 s) F1@k_THP / own F1: 18V 0.505/0.527; 24V 0.296/0.296; 25V 0.229/0.245. Direction on reversed-order edges: 24V 0.21, 25V 0.11.
- SHP sensitivity: 18V own F1 0.545 (1 s), 0.564 (20 s); 24V 0.300 (1 s), 0.272 (20 s); 25V 0.228 (1 s), 0.261 (20 s). Tables in G10_SHP.md, G10_PTR.md.
- Decision: converged THP remains the strongest baseline on F1@k_THP on all three networks (SHP's own graph is marginally higher on 18V: 0.527-0.564 vs 0.523); G2-G9 conclusions unchanged.
- Exploratory (not pre-registered as cross-method comparison): on order-reversed expert edges, order-based methods (PTR, SHP, THP) agree with the expert direction on 0.04-0.25, order-free/offset-aware ones on 0.41-0.67.

## Response to review of draft v2 (2026-11-05)
1. Theorem 1 scope now in abstract and introduction: reversal lies in the delay class with bound ML (L <= K-1), not claimed within the same bound M.
2. Proposition 1 restated with explicit hypotheses (only c->e vs e->c; no-edge not considered; reversed delay unbounded), a per-truth iff (D + delta <= 2B), and the "some / no admissible offsets" corollary;
   sufficiency is a pointwise construction reproducing the joint law (checked numerically); necessity uses A1-A2 for deconvolution.
3. OTH removed from the title; presented as a diagnostic probe, not an empirical improvement.
5. Discussion recommendation (v) corrected: F1 against the expert graph bounds estimator quality only up to 1 - overlap, so neither from above nor below unless the overlap is known.
   Discussion also states that the 4B placement is by estimate.
STRIC v4: not included. It is evaluated only on synthetic data, the auditor's own verdict is NO-GO, and the Huawei logs have no incident root labels on which it could be tested.

## Pre-registration G11: consistent compensator (written 2026-11-05, before running; response to review of draft v3, P0)
- Issue: the intensity uses the smoothed kernel kappa(x) = beta exp(-beta max(x,0)) sigmoid(x/gamma) over pairs with |t_n - t_m| <= win, but the v1 "exact" compensator integrates the unsmoothed, untruncated kernel.
- Size of the mismatch per source event (offset differences up to 120 s): <= 0.1% at beta^-1 = 30-60 s, <= 1.8% at 120 s, <= 2.7% at 300 s (win 1200 s).
- Fix (OTH v2, comp='consistent'): compensator = exact integral of the same kernel over the same observed-time window and [0, T], at the offset-corrected lag, per source event and target type; antiderivative tabulated on a 0.02 s grid. Unit check against brute-force integration: max abs error < 1e-5.
- Runs: (a) TEST_OTH_SYNTH.py consistent (must PASS); (b) the G9 grid (4 beta x 3 l1, offsets on) with consistent fitting and consistent held-out NLL, plus the no-offset ablation at beta^-1 = 60 s, l1 = 1e-3 (the G5 setting).
- Decision rule: if the held-out-selected consistent OTH reaches F1@k_THP >= THP on any network, the G5/G9 conclusions are revised and reported as such; otherwise they stand, and the paper states the objective is consistent.

## Response to review of draft v3 (2026-11-05)
- P0 4B note in THEORY_v2: Reading line restated with A1-A3 and "edge assumed to exist"; Scope remark added (common latent cause / no relation outside the hypotheses) in THEORY_v2 and main.tex; Limitations updated.
- P0 compensator: OTH v2 consistent compensator (G11, running). Paper's likelihood now states the consistent compensator and the size of the old mismatch.
- P0 offsets not calibrated: Evidence paragraph now says the 4B comparison is not an identifiability test and lists why.
- P1 G8 interpretation: synthetic sufficiency vs real mismatch separated explicitly.
- P1 pre-registration: claims narrowed to G1b, G2-G11; Appendix A lists the status of every result.
- P1 bibliography: verified BibTeX being built (refs.bib + REFS_VERIFICATION.md).

## Pre-registration G12: third-party benchmark, NeurIPS 2023 CSL datasets (written 2026-11-05, before any method or order statistic is computed on them)
Data: github.com/gcastle-hub/dataset, folder csl_espk, commit 1858e9c (added 2026-01-05), MIT licence. Six datasets; README: "1 real dataset, and 5 simulation datasets based on domain knowledge".
Only file-level facts were looked at before writing this: sizes, 31-49 alarm types, 35-100 devices, 7 days (1, 2, 3, 5; with topology) or 27/31 days (4, 6; no topology);
dataset 4's true_graph contains a cycle; dataset 6 has coarse timestamps (9% unique). We do not assert which dataset is the real one; results are reported per dataset.
rca_prior.csv (type sets with one root, no timestamps) is NOT used: it cannot be aligned with episodes.
Reference: true_graph.npy (for simulated datasets this is the generating graph; for the real one, an expert graph).
Split: first 50% of each dataset's time span for fitting, the rest held out (OTH selection only).
Methods (all fitted on the first half, no use of the reference graph):
- THP converged: gcastle 1.0.4 via THP_LEARN.py, BIC, delta 0.1, max_hop 1 with topology (0 without), max_iter 300.
- SHP: official code (commit ab5523b), decay 0.22, reg 0.3, BIC, dt 5 s.
- PTR: patent rule as in G10 (300 s windows).
- NPHC pooled: H = 300 s, as in G2.
- OTH v2 (consistent compensator): offsets on, l1 = 1e-3, beta^-1 in {30, 60, 120, 300} s (win = max(600, 4/beta)), beta selected by held-out NLL; plus the no-offset ablation at the selected beta.
Metrics: F1 at k = |reference edges| (top-k by score; methods with fewer positive scores use their positive set), each method's own-graph F1 where it has one,
order audit on the fitting half (forward share of each reference edge, >= 20 untied co-occurrences on the same device, binomial p < 0.01: counts forward / reversed / n.s.),
direction accuracy on reference edges overall and on significantly reversed-order edges.
Decision rules:
- D1 (method claim on a third-party benchmark): OTH-selected F1@k >= the best baseline's F1@k on at least 4 of 6 datasets.
- D2 (Corollary prediction): where a dataset has >= 5 significantly reversed-order reference edges, the order-based methods (THP, SHP, PTR) orient fewer than half of them in the reference direction.
- If a dataset has no significantly reversed-order edges, the offset question does not arise there; this is reported, not counted against OTH.
Compute: 2 CPUs; THP runs use checkpoint/resume; runs may span several sessions. No result is reported before all methods on a dataset are complete.
- G12 implementation note (written before computing): order audit uses the nearest same-device lag within 300 s (as in G6), ties excluded; NPHC scores are clipped at 0 before ranking.
- G12 order audit (data property, computed 2026-11-05; method results withheld until all methods finish per dataset):
  significantly forward / reversed / n.s. reference edges: ds1 48/0/49; ds2 89/0/61; ds3 43/0/22; ds4 12/8/63; ds5 88/0/5; ds6 1/5/49 (ds6 median tie share 0.50).
  Reading: the four 7-day datasets with topology show no order reversal at all (their simulator makes cause-first order reliable); reversals occur only in ds4 and ds6.
- Runs queued: THP (G12_THP.sh, checkpointed), SHP (G12_SHP.sh), OTH (G12_OTH_chain.sh, starts after G11).
- Run note 2026-11-05 07:55 UTC: SHP G12 process (pid 15409) paused with SIGSTOP to give G11 a full CPU; resume with kill -CONT 15409 after G11 completes. Pausing does not change results.
- Run note 2026-11-05: background jobs here are capped at 2 h; local G11 (21/39 cells), G12 THP (ds3 iter 8), SHP and OTH were stopped. Remaining runs moved to the user's server via A2_server_package.zip (same code, same pre-registered settings; THP restarts from iteration 0 because pickle checkpoints are never packaged; the search is deterministic).
- Run note 2026-11-06 02:10 UTC: G11 (remaining 18 cells) and G12 (THP, SHP, OTH) started on the author's server (Ubuntu 20.04, conda env Python 3.11, jax 0.4.30, gcastle 1.0.4, SHP commit ab5523b) via run_all.py. A duplicate start was stopped within 2 min, before any cell or THP iteration completed; THP partial files were deleted and the runs restarted once.

## G11 results (2026-11-06)
- All 39 cells complete (21 run in the cloud sandbox, 18 on the author's server; same code, same settings; no duplicate cells).
- F1@k_THP, consistent objective: G5 setting with offsets 0.336 / 0.278 / 0.174 and without 0.355 / 0.269 / 0.202 (identical to v1 to three decimals);
  held-out-selected 0.355 / 0.306 / 0.165 (v1: 0.336 / 0.315 / 0.165); oracle 0.374 / 0.315 / 0.202. THP 0.523 / 0.352 / 0.266.
- Pre-registered decision: consistent-objective OTH >= THP on 0/3 networks -> **G5/G9 conclusions unchanged.**
- Direction on reversed-order edges, held-out-selected cells: 24V 0.667, 25V 0.556.
- Paper tables updated (main.tex, A2_network.tex).

## Response to audit of package 15b (2026-11-06)
- Recommendation (iii) restated as a theoretical identifiability condition, not an operational rule. Surrogate remark extended: windowed kernel, pair-window truncation, censoring at 0 and T.
- 'Released' claims replaced by 'will be released at submission'; Data Availability updated.
- Self-contained reproducibility release A2_release.zip: all scripts, all result files and inputs (incl. G5/G9 results needed by G11), both data sets with manifests, requirements, run table; smoke-tested in place (THEORY_CHECKS, MAKE_FIGS, TEST_OTH_SYNTH consistent PASS, G11 decision recomputed 0/3).
- Audit of release v4 (2026-11-06): THEORY_CHECKS regime labels replaced by an illustrative lag-to-offset ratio; 'two sides of Proposition 1' wording removed from both drafts; README notes OTH gate runtime and that G12 is not used in any claim.

## Internal review of the manuscript, 2026-11-06
- Numeric cross-check of 86 numbers in the manuscript against result files: all matched.
- Exploratory additions computed for the revision (AUDIT_EXTRA.py -> AUDIT_EXTRA.md): F1 at k = |reference| for ranking estimators (24V 0.21-0.37, 25V 0.28-0.31);
  cross-estimator Jaccard (between estimators 0.28/0.25 vs with expert 0.16/0.12 on 24V/25V); Wilson intervals for Table 2 (order-robust estimators not distinguishable from 0.5);
  Benjamini-Hochberg counts for edge-order tests (counts change little: 18V 18/4, 24V 22/25, 25V 33/31 forward/reversed).
- Manuscript revised accordingly: OTH-only simulation claims; offsets vs wrong expert direction stated as observationally equivalent; implied overlap 'roughly a third' (F1 at k=r);
  Theorem 1 (tau range, offset shift, tightness counterexample, graded graphs), partial-reversal remark (acyclicity), Corollary quantifier, Prop 1 (A1 one event per type, observable 2B form),
  Prop 3 hypotheses, Prop 4 general k; lag-vs-4B illustration removed; OTH settings listed; G12 disclosed; fourteen pre-specified experiments; draft notes removed; references fixed; notation (D_max, R, n_dev, lambda_1).

## Pre-registration G13 and G14 (written 2026-11-06; response to the internal review: only OTH had been run on the simulator; gamma sensitivity missing)
G13: all estimators on the simulated logs.
- Data: the G8b/G8c generator (no repeated alarms), p = 0 (generating graph = expert DAG) and p = 0.30, seeds 0 and 1, 24V and 25V: 8 datasets (G13_SIM.py; event counts reproduce G8c exactly).
- Estimators: THP converged (THP_LEARN.py full mode, hop 1, BIC, delta 0.1, max_iter 300), pooled NPHC (H = 300 s), SHP (dt 5 s, authors' settings), OTH (as in G8c).
- Scoring: F1 at k = r against the generating graph Dg and against the expert DAG D; THP scored on its own graph.
- Question (descriptive): does each estimator recover Dg in simulation? The manuscript's claim about simulation is restricted to the estimators for which F1 vs Dg >= 0.8 on both networks at p = 0.
- Disclosure: during implementation checks one dataset (SIM_24V_p30_s0) was fitted with OTH and NPHC before this block was written: OTH F1 vs Dg 1.000 (vs D 0.423, identical to G8c), NPHC F1 vs Dg 0.292 (vs D 0.248). No other G13 result has been seen.
G14: OTH sensitivity to gamma on real data.
- Selected G11 cells per network (offsets on, consistent compensator), gamma in {0.25, 4} s (G11 used 1 s); 6 fits.
- Report F1 at k_THP and direction on reversed-order edges. Decision: if any gamma gives F1@k_THP >= THP on any network, this is reported and the G11 conclusion is qualified; otherwise the conclusion is stated as robust to gamma in [0.25, 4] s.
- Run note 2026-11-06 08:28 UTC: G13 and G14 started on the author's server (run_g13.py); 8 simulated datasets written; THP on 4 datasets in parallel.

## G12, G13, G14 results (2026-11-11; all runs on the author's server, ALL_DONE; summary in G12_summary.csv, G13/server/, G12/server/)
G12 (six NeurIPS 2023 CSL datasets, fitting half). F1 vs reference (THP own graph; others at k = r):
| ds | r | rev | THP | SHP | PTR | NPHC | OTH selected | OTH no offsets |
| 1 | 97 | 0 | 0.738 | 0.433 | 0.278 | 0.216 | 0.979 | 0.979 |
| 2 | 150 | 0 | 0.783 | 0.540 | 0.387 | 0.207 | 0.927 | 0.940 |
| 3 | 65 | 0 | 0.751 | 0.538 | 0.354 | 0.246 | 0.985 | 0.985 |
| 4 | 83 | 8 | 0.284 | 0.321 | 0.279 | 0.181 | 0.325 | 0.373 |
| 5 | 93 | 0 | 0.721 | 0.720 | 0.355 | 0.269 | 1.000 | 1.000 |
| 6 | 55 | 5 | 0.031 | 0.161 | 0.079 | 0.018 | 0.182 | 0.218 |
- D1: OTH-selected >= best baseline on 6/6 datasets -> **D1 met (method claim on a third-party benchmark)**. Margins: large on the four simulated datasets (0.93-1.00 vs 0.72-0.78), negligible on ds4 (0.325 vs 0.321) and small on ds6 (0.182 vs 0.161).
- The no-offset ablation is equal or better on every dataset: the gain comes from the estimator (continuous-time penalised topological Hawkes fit with the consistent compensator), not from the offsets.
- D2 (reversed-order edges, ds4 n = 8, ds6 n = 5): reference direction recovered by THP 1/8 and 0/5, SHP 1/8 and 0/5, PTR 0/8 and 0/5 (all < 1/2 -> **D2 met**); OTH selected 6/8 and 3/5, NPHC 5/8 and 2/5.
- THP ran to convergence on all six (10-218 edges).
G13 (simulated logs, F1 vs generating graph Dg, mean of 2 seeds; p = 0 / p = 0.30): OTH 0.92-0.94 / 0.996-0.997; THP (own graph) 0.63-0.77 / 0.54-0.67; SHP 0.37-0.39 / 0.38-0.40; NPHC 0.28-0.33 / 0.25-0.29.
- Pre-registered restriction: only OTH reaches F1 vs Dg >= 0.8 on both networks at p = 0, so the manuscript's simulation claim applies to OTH only. THP, SHP and NPHC fail to recover the generating graph even on model-matched logs.
G14 (gamma in {0.25, 4} s): OTH F1@k_THP 18V 0.374/0.336, 24V 0.259/0.259, 25V 0.138/0.174; none reaches THP -> G11 conclusion robust to gamma in [0.25, 4] s.

## Pre-registration G15: dispersion-ordering estimator (DO) (written 2026-11-11, before any DO fit on any dataset)
Motivation: a positive identifiability result complementing Theorem 1 (THEORY_v3): for a linear Hawkes process with non-negative kernels and an acyclic integrated kernel matrix G
(no self-excitation), the mean intensities Lambda and the integrated covariance C are invariant to per-type offsets and identify G: C = R diag(Lambda) R^T with R = (I-G)^-1, so C_ii >= Lambda_i
with equality iff i has no parents (root types are Poisson, effects are over-dispersed), and the recursion on Schur complements identifies the whole DAG. No event order is used.
Estimator (G15_DO.py), fixed before any run:
- Counts X[w,u,i] of type i on device u in consecutive windows of H seconds; neighbourhood aggregates Z[w,u,j] = sum over v in N(u) (device and its topological neighbours; N(u)={u} without topology).
- X and Z centred per device over windows. Dispersion ratio of type i given a set A: residual sum of squares of X_i regressed (OLS, pooled over devices) on {Z_j, j in A}, divided by the total count of i.
- Order: start with A empty; repeatedly move to A the remaining type with the smallest ratio. Types with zero count go last.
- Edge score j->i for j before i in the order: OLS coefficient of X_i on the Z of all predecessors, standardised (coef * sd(Z_j)/sd(X_i)), clipped at 0. Edges ranked by score.
- H = 600 s primary; 300 s and 1800 s reported as sensitivity only.
Runs and rules:
- Gate (simulated logs of G13, 8 datasets, generating graph known): pass if mean F1 at k = r against the generating graph >= 0.8 on both networks at p = 0. If the gate fails, DO is reported as failing in finite samples and is not run as a method on real data (results still reported if run for diagnosis, labelled exploratory).
- If the gate passes: six CSL datasets (fitting half, as G12; F1 at k = r vs true graph; D3: DO >= best of THP, SHP, PTR, NPHC on at least 4 of 6) and the three Huawei networks (training periods; F1 at k_THP and at k = r vs expert DAG, direction on reversed-order edges; descriptive, compared with THP and OTH).
- The population version of the theorem is checked on random DAGs (exact matrices) in THEORY_CHECKS_V3.py.
Also (exploratory, no new fits): STATS_LIGHT.py computes edge-bootstrap intervals for F1 of THP and OTH on the nine networks and a paired test across networks.

## G15 results (2026-11-11)
- Population check (THEORY_CHECKS_V3.py): 2000 random DAGs, G recovered exactly from (Lambda, C) (max error 1e-15); C_ii = Lambda_i iff no parents.
- Gate on the G13 simulated logs (H = 600 s, p = 0): mean F1 vs generating graph 0.708 (24V), 0.625 (25V); order accuracy 0.76 / 0.68 -> **gate FAIL** (threshold 0.8).
  For comparison on the same logs (G13): OTH 0.92-0.94, THP 0.63-0.77, SHP 0.37-0.39, NPHC 0.28-0.33.
- Reading: the identifiability result holds, but in this regime the over-dispersion is tiny (dispersion ratios 0.99-1.00 for all types, because each event has few children per device),
  so the plug-in ordering has low power. Per the pre-registered rule DO is not run as a method on CSL or Huawei data. No tuning after the gate.

## STATS_LIGHT (exploratory, 2026-11-11) and a correction to the reading of G12 decision D1
- Edge-bootstrap intervals and paired tests on nine networks: STATS_LIGHT.md.
- **Caveat on D1.** As pre-registered, D1 compared OTH at k = r (the true number of edges) with THP's own graph. On the simulated CSL datasets THP recovers every true edge but over-selects
  (166, 218, 108, 165 edges for r = 97, 150, 65, 93), so its F1 is lowered by size alone. At matched size k = k_THP the two are equal on CSL 1, 3, 4, 5 (difference 0.000), +0.011 on CSL 2, +0.092 on CSL 6;
  on Huawei OTH is lower at k_THP (-0.19, -0.07, -0.09). D1 is met as written, but the margin on CSL reflects scoring OTH at the oracle size, not better edge recovery.
  What OTH adds on those datasets is a ranking whose top-r is nearly exact; THP returns an unranked, over-sized graph.
## Pre-registration G16: a size rule for OTH that does not use the reference (written after seeing F1 at k = r and at k = k_THP, before computing any own-size result)
- Rule: sort the off-diagonal scores in decreasing order s_1 >= s_2 >= ...; k_hat = argmax over k in [5, K(K-1)/2] of log(s_k / s_(k+1)) (largest relative gap); OTH's own graph = top k_hat edges.
- Same score files as STATS_LIGHT. Report k_hat, F1 of OTH's own graph and of THP's own graph on the nine networks.
- D4: OTH own-graph F1 >= THP own-graph F1 on at least 6 of 9 networks -> OTH with the gap rule is reported as a complete estimator; otherwise OTH is reported as a ranking method whose size must be supplied.

## G16 results (2026-11-11)
- k_hat by the largest-gap rule: CSL 1/2/3/5 (simulated): 95, 129, 67, 94 against r = 97, 150, 65, 93; OTH own-graph F1 0.979, 0.918, 0.985, 0.995 vs THP own graph 0.738, 0.783, 0.751, 0.721.
- CSL 4: k_hat = 6, F1 0.045 vs 0.284 (rule fails); CSL 6: 0.129 vs 0.031. Huawei: 18V 0.450 vs 0.523; 24V 0.302 vs 0.352; 25V 0.290 vs 0.266.
- D4: OTH own graph >= THP on 6/9 networks -> met. Reading: on the simulated benchmark OTH separates true from false edges cleanly and finds the right size without the reference;
  on the real or real-like logs (Huawei, CSL 4, CSL 6) there is no consistent advantage.

## Exploratory look at durations and repeats (2026-11-11, full files; motivates G17)
- end_timestamp: 24V and 25V have zero duration for 99.7-100% of alarms, so alarm duration carries no information on the microwave networks; durations exist on 18V, CSL 1, CSL 4 and half of CSL 6. The duration idea is dropped.
- Repeats: 96-99.9% of alarms have an earlier alarm of the same type on the same device; the gap to it is below 600 s for 83% (24V), 67% (25V), 38% (18V), 54% (CSL 4), 93% (CSL 6; median gap exactly 60 s, i.e. periodic re-raising).
## Pre-registration G17: collapsing repeated alarms (written 2026-11-11, before any fit on collapsed data)
- Hypothesis: re-raised alarms, not offsets, are what breaks Hawkes-type estimators on the real logs (G8: repeats were the largest single-factor loss).
- Preprocessing (G17_PREP.py): within each (type, device), drop an alarm if the previous alarm of that type on that device started less than rho seconds earlier (keep burst starts). rho = 600 s primary; 300 and 1800 s sensitivity for OTH only.
- Data: Huawei 18V/24V/25V and CSL 4, CSL 6 (the real or real-like logs), same training periods as before; the later period is used only for OTH selection.
- Estimators on collapsed data: OTH v2 (consistent compensator, offsets on, l1 = 1e-3, beta^-1 in {30, 60, 120, 300} s selected by held-out surrogate score; no-offset ablation at the selected beta);
  THP converged (BIC, delta 0.1, hop 1 with topology); SHP (dt 5 s). THP and SHP run on the server; OTH here.
- Metrics against the expert / reference DAG: THP own graph; OTH at k = collapsed-THP size, at k = r, and own size by the G16 gap rule; direction on the reversed-order edges (lists from the original data).
- D5 (real-data claim for collapse + OTH): on at least 2 of the 3 Huawei networks, OTH on collapsed data at matched size is >= both converged THP on the original data (0.523, 0.352, 0.266) and THP on the collapsed data.
- D6 (descriptive): does collapsing raise F1 of each estimator relative to its original-data value? Reported per network; no claim if mixed.
- Run note 2026-11-11 04:09 UTC: G17 THP and SHP started on the author's server (run_g17.py); OTH running in the sandbox.

## G17 results (2026-11-11; Huawei complete, CSL 4/6 and sensitivity fits still running in the sandbox at time of writing)
- Collapse (rho = 600 s) keeps 6,795 / 6,177 / 10,428 training events (18V / 24V / 25V).
- THP converged on collapsed data: 0.527 / 0.332 / 0.240 (original 0.523 / 0.352 / 0.266); CSL 4 0.314 (0.284), CSL 6 0.031 (0.031). SHP own graph on collapsed data: 0.550 / 0.235 / 0.325.
- OTH on collapsed data: at the collapsed-THP size 0.364 / 0.241 / 0.213; at k = r 0.435 / 0.423 / 0.284 (original 0.406 / 0.328 / 0.291); own size by the gap rule 0.455 / 0.415 / 0.293.
- **D5: 0/3 Huawei networks -> no real-data claim for collapse + OTH.** D6: mixed (OTH at k = r improves on 24V only; THP and SHP move in both directions).
- Reading: re-raised alarms are not what separates the estimators from the expert graph on these logs.

### G17 addendum (2026-11-11, after local OTH job stopped at the 2 h background limit)
- Primary rho=600 s cells are complete for all five datasets. CSL4: OTH at r 0.253 (no-offset 0.349), at collapsed-THP size 0.257, gap rule 0.337; THP collapsed 0.314, SHP collapsed 0.290. CSL6: OTH at r 0.200 (no-offset 0.255), at collapsed-THP size 0.094, gap rule 0.198; THP collapsed 0.031, SHP collapsed 0.148.
- D5 unchanged: 0/3 Huawei networks -> no real-data claim.
- Sensitivity is INCOMPLETE: only rho=300 s for 24V (0.350 at r) and 25V (0.311 at r) finished; rho=300 s for 18V and all rho=1800 s cells were not run. The job was not restarted. Sensitivity is reported as partial and is not used for any claim.

## Manuscript v9 (2026-11-11) and novelty check of the dispersion result
- Literature check: the dispersion argument is that of overdispersion scoring for Poisson DAG models (Park & Raskutti, NeurIPS 2015); related: Poisson branching SCM via cumulants (Qiao et al., arXiv:2403.16523), equal-variance SEM (Peters & Buhlmann 2014; Chen, Drton & Wang 2019). The result is therefore stated as a Proposition and claimed only as a transfer to integrated Hawkes counts with offset invariance.
- A2_network.tex v9 integrates G12 (with the D1 caveat), G13, G14, G15, G16, G17, STATS_LIGHT; 18 pages. v8 kept as A2_network_v8_backup.tex.

## Pre-registration G18: frozen test of the G16 size rule on logs not used to choose it (written 2026-11-11 after an internal review of draft v10, before any gap-rule value is computed on these logs)
- Data: the eight simulated logs of G13 (24V/25V topology, p in {0, 0.30}, two seeds). OTH scores (score_OTH.npy) and converged THP graphs exist from G13; the gap rule was never applied to them. No new fits.
- Rule frozen as in G16: k_hat = argmax over k in [5, K(K-1)/2] of log(s_k / s_(k+1)) on the sorted off-diagonal OTH scores.
- Metrics: k_hat against r; F1 of OTH's own graph and of THP's own graph against the generating graph Dg.
- D7: the rule is called validated on held-out simulated logs if |k_hat - r| / r <= 0.10 on at least 6 of 8 logs AND OTH own-graph F1 >= THP own-graph F1 on at least 6 of 8. Otherwise it is reported as not validated beyond the datasets on which it was written.
- Stated limitation in advance: the simulator is OTH's own model, so success here is validation on model-matched data only, not on independent third-party data.

## G18 results (2026-11-11)
- Implementation check: the script reproduces the G16 sizes on CSL 1/2/3/5/4/6 (95, 129, 67, 94, 6, 7).
- Held-out simulated logs: p = 0.30 logs: k_hat 137, 140, 148, 149 against r = 137, 137, 148, 148; OTH own-graph F1 0.99-1.00 vs THP 0.50-0.73. p = 0 logs: k_hat = 7 on all four (largest relative gap falls among the top scores); OTH own-graph F1 0.09-0.10 vs THP 0.59-0.85.
- **D7 not met: size within 10% on 4/8, OTH own >= THP own on 4/8 -> the size rule is NOT validated.** Consequence: OTH is reported as a ranking method whose graph size must be supplied; the G16 own-graph results on CSL are kept as descriptive only. Manuscript v11 changed accordingly.

## Pre-registration G19-G22: robustness runs requested by an internal review of draft v10 (written 2026-11-11, before any of these fits; all on the author's server, CPU)
Code change: OTH.fit gains init_al (default 0.01) and init_o (default 0) for random starts; defaults reproduce all earlier fits.
### G19 OTH optimisation robustness on Huawei (training/held-out periods as in G11; consistent compensator; offsets on)
- At the G11-selected cell of each network (18V: beta^-1 300 s, l1 1e-3; 24V: 30 s, 1e-4; 25V: 30 s, 1e-3): five starts (seed 0 = original init; seeds 1-4 with init_al = 1.0, init_o = 0.5), and seed 0 with 6000 steps.
- Extended kernel grid on the side where selection hit the boundary, at the selected l1, seed 0: 18V beta^-1 in {600, 1200} s; 24V/25V beta^-1 in {5, 10, 15} s. Selection by held-out surrogate score over the union of the G11 grid and the extension.
- Metrics: final objective, held-out score, F1 at k_THP (38/79/70) and at k = r.
- D8: the real-data conclusion is called robust to optimisation if, on every network, all five starts, the 6000-step fit and the cell selected on the extended grid have F1 at k_THP below converged THP (0.523/0.352/0.266). Otherwise it is reported as optimisation-dependent.
### G20 swapped temporal split
- Train on the second period (18V: days 120-240; 24V/25V: days 3-6), hold out the first. THP converged (BIC, delta 0.1, hop 1 with topology); OTH (offsets on, l1 1e-3, beta^-1 in {30, 60, 120, 300} s by held-out score; no-offset ablation at the selected beta).
- Metrics: THP own-graph F1; OTH at the new k_THP and at k = r.
- D9: "no advantage of OTH at matched size" is called replicated on the second split if OTH at k_THP < THP on at least 2 of 3 networks. Two splits give two values per network; no interval is claimed.
### G21 sample complexity of the dispersion-ordering estimator (simulation only)
- Simulator of G13 (p = 0, expert DAG as generator, offsets within +-B_hat, exponential delay 40 s, base rate matched to the real volume per unit time), 24V and 25V topology, seeds 0-2.
- Conditions: duration T in {3, 12, 24} days at branching strength 0.3 (the G13 value); strength in {0.6, 0.9} at T = 3 days. DO estimator of G15 with H = 600 s, top r edges, F1 against the generating graph.
- D10 (descriptive): report mean F1 per condition; state whether F1 >= 0.8 is reached and whether F1 increases with T and with strength on both networks. No real-data use.
### G22 completion of the G17 sensitivity over rho
- Collapsed data with rho in {300, 1800} s; OTH as in G17 on COL_18V_r300 and COL_{18V,24V,25V}_r1800 (24V/25V at 300 s exist). No THP/SHP on these.
- D11: the G17 conclusion is called robust to rho if OTH at k = original k_THP is below original converged THP on all three Huawei networks for both rho values.

## G21 results (2026-11-11; run in the sandbox, the simulation is fast; G21/G21_DISP.md)
- Mean F1 of the dispersion-ordering estimator against the generating graph (3 seeds): T = 3 / 12 / 24 days at strength 0.3: 24V 0.676 / 0.798 / 0.800; 25V 0.682 / 0.775 / 0.800. Strength 0.6 / 0.9 at 3 days: 24V 0.786 / 0.771; 25V 0.689 / 0.750.
- Median count dispersion of non-root types: 1.000-1.003 at strength 0.3, 1.006 at 0.6, 1.013-1.019 at 0.9; roots 0.995-1.000.
- D10 (descriptive): F1 increases with duration on both networks and reaches 0.80 only at eight times the real three-day volume; it increases with strength on 25V and non-monotonically on 24V. Reading: a sample-complexity limitation, not a failure of identifiability.
- Note: G21 was pre-registered as a server run; it was run in the sandbox instead because it takes seconds. Same script, same seeds as specified.

## G19, G20, G22 results (2026-11-12; server runs ALL_DONE; G19/G19_ROBUST.md, archive in G19/server)
- G19 (multi-start, 6000 steps, extended kernel grid). F1 at k_THP over five starts: 18V 0.336-0.374, 24V 0.259-0.306, 25V 0.165 (all five); 6000 steps: 0.355 / 0.306 / 0.165 (unchanged from 3000). Mean Jaccard of top-k_THP edge sets between starts: 0.72 / 0.69 / 0.96.
  Extended grid: the held-out surrogate score keeps improving monotonically towards the new boundary (18V selects beta^-1 = 1200 s, 24V/25V select 5 s), F1 at k_THP of the selected cell 0.336 / 0.278 / 0.193; best over all extended cells 0.336 / 0.306 / 0.193. Converged THP: 0.523 / 0.352 / 0.266.
  **D8 met: the real-data conclusion is robust to optimisation.** Note: the held-out surrogate is monotone in the kernel rate over the whole range tried, so it does not locate an interior optimum; F1 is flat across that range.
- G20 (swapped split, training on the second period). THP own graph: 18V 0.621 (47 edges), 24V 0.349 (75), 25V 0.312 (70). OTH at the new k_THP: 0.483 / 0.189 / 0.183 (no offsets 0.483 / 0.208 / 0.193); at k = r: 0.522 / 0.277 / 0.324. **D9 met (3/3): no advantage of OTH at matched size on the second split.** At k = r OTH exceeds THP's own graph on 25V only (0.324 vs 0.312).
- G22 (rho sensitivity). OTH at the original k_THP: rho = 300 s: 0.374 / 0.241 / 0.202; rho = 1800 s: 0.393 / 0.287 / 0.193 (18V / 24V / 25V), all below original converged THP. **D11 met: the G17 conclusion is robust to rho in {300, 600, 1800} s.** (24V/25V at 300 s from the sandbox fits of G17; the rest from the server.)


## Pre-registration G23: moment-guided graph-size selection for OTH (written 2026-11-21, before any value of the new rule is computed)
- Motivation: the largest-gap rule failed its frozen test (G18). Proposition 5 says that, for an acyclic topological Hawkes process, long-window counts satisfy a linear relation between a type's counts and the neighbourhood-aggregated counts of its parents, with offset-invariant second moments. We use these second moments, not the ranking scores, to choose the size.
- Method (MGS): windows of H = 600 s on the training period; X[w,u,i] = count of type i on device u; Z[w,u,j] = sum of X over the neighbourhood of u (u itself when no topology). Edges enter in the order of the OTH ranking (score of c->e = alpha[e,c]). For size k, parents P_i(k) = sources of the top-k edges into i; RSS_i(k) = residual sum of squares of the least-squares regression of centred X_i on centred Z_{P_i(k)}, computed from the covariance matrices only.
  BIC(k) = N * sum_i log(RSS_i(k) / N) + k * log(N), N = number of (window, device) cells; k_hat = argmin over k in [1, K(K-1)/2]. No use of the reference graph, no tuning constant.
- Stage 1 (development; these nine networks have been seen, so this is not validation): same stored OTH scores and THP graphs as G16.
  D12a: k_hat within 10% of r on at least 3 of CSL 1, 2, 3, 5; D12b: OTH own-graph F1 with MGS >= THP own-graph F1 on at least 6 of 9 networks; D12c: no collapse (k_hat >= 0.5 r) on CSL 1, 2, 3, 5.
- If Stage 1 fails any of D12a-c: stop; the rule is reported as a negative result and the manuscript keeps its present framing.
- If Stage 1 passes: Stage 2 = frozen test on the eight G13 simulated logs with the G18 criterion D7 (size within 10% on >= 6/8 and OTH own >= THP own on >= 6/8), rule and H unchanged. Only Stage 2 counts as validation, and only within our simulator.

## G23 stage 1 result (2026-11-21; work/G23/G23_STAGE1.md)
- MGS selects k_hat at or near the maximum allowed size on every network: 153 (18V, the maximum), 275 / 296 (24V / 25V), 461-861 on CSL 1, 2, 3, 5 against r = 65-150.
- D12a: 0/4 (need 3); D12b: 3/9 (need 6); D12c: true. **Stage 1 FAILS -> stop.** No Stage 2. The rule is a negative result; the manuscript keeps its framing.
- Reading: long-window counts of almost all type pairs are positively correlated (shared bursts), so every added regressor lowers the residual and a BIC on second moments never stops. This agrees with G15/G21 and with the NPHC results: second-order count statistics do not separate edges from non-edges at these volumes.
- The rule was not modified after seeing this result.

## Pre-registration G24: Topology-Constrained Conditional-Moment inference (TCCM) (written 2026-11-21, before the estimator is run on any data)
- Model statement (to be proved in the manuscript if the gates pass): in a topological Hawkes process with acyclic type graph, alpha[i, j] = expected children of type i on each neighbouring device per event of type j,
  the count N_iu of type i on device u in a long window H satisfies, conditionally on the counts of its parent types, N_iu ~ Poisson(mu_i H + sum_j alpha_ij Z_ju), Z_ju = sum over v in N(u) (u included) of N_jv
  (cluster representation; window-edge effects of order delay / H are ignored). Constant per-type reporting offsets change this only through the same edge effects. No kernel, no event order is used.
- Estimator: windows of H = 600 s; for target type i and parent set P, the Poisson identity-link log-likelihood with non-negative coefficients is maximised by EM; score(i, P) = loglik - 0.5 (|P| + 1) log N, N = windows x devices.
  Greedy hill climbing from the empty graph adds the acyclic edge j -> i with the largest positive score gain until none remains. The returned graph is TCCM's own graph; no reference size is used; no tuning constant other than H.
- Stage A (model-matched simulation, generator of G21: 24V and 25V topology, expert DAG as generator, 3 days, strength 0.3, seeds 0-2). Gate A: mean F1 against the generating graph >= 0.80 on both networks (the gate the dispersion-ordering estimator failed in G15)
  and mean |k - r| / r <= 0.20 on both. If Gate A fails: stop, report as negative, manuscript unchanged.
- Stage B (only if A passes; third-party): CSL 1, 2, 3, 5 fitting halves. Gate B: TCCM own-graph F1 >= converged THP own-graph F1 on at least 3 of 4.
- Stage C (only if B passes; descriptive, no gate): Huawei 18V/24V/25V and CSL 4, 6 against THP at THP's own size and TCCM's own size; H in {300, 1800} s sensitivity; simulations with repeated alarms and bursty immigrants (G8 settings).
- A method claim requires A and B. Agreement with the expert DAG on Huawei is never read as correctness.

## G24 stage A result (2026-11-21; work/G24/G24_STAGE_A.md)
- TCCM own graph on six simulated logs: mean F1 against the generating graph 0.444 (24V) and 0.526 (25V); sizes 101-109 against r = 137 / 148 (mean error 0.24 / 0.29). **Gate A FAILS -> TCCM as specified is a negative result; no Stage B/C.**
- Descriptive observation made after the gate (not part of it): 26-61 of the selected edges per log are reference edges in the reverse direction, i.e. the errors are mostly orientation errors.
- Skeleton diagnostics of the same six graphs (G24_SKELETON.py, descriptive): skeleton precision 0.99-1.00, skeleton recall 0.68-0.80, share of recovered pairs oriented correctly 0.40-0.75.
  Reading: window counts say which pairs of types are linked, at a size chosen without the reference and with almost no false pairs, but they do not orient the pairs; timing-based scores rank and orient but do not give a size (G16, G18, G23).

## Pre-registration G25: count-skeleton + temporal orientation (hybrid "TCCM-O") (written 2026-11-21 after the G24 diagnostics above, before any hybrid graph is computed)
- Method: (1) skeleton = pairs {a, b} joined by an edge of the TCCM graph (G24 estimator unchanged, H = 600 s); (2) each pair is oriented a -> b if the OTH score of a -> b exceeds that of b -> a (stored OTH fits; no acyclicity repair). The size is TCCM's; the reference graph is not used.
- Stage 1 (development: these datasets and their OTH scores have been seen; TCCM has never been run on them): CSL 1, 2, 3, 5 (fitting halves, OTH scores of G12) and Huawei 18V / 24V / 25V (training periods, OTH scores of G5).
  Gate 1a: on CSL 1, 2, 3, 5 the hybrid's own-graph F1 >= converged THP own-graph F1 on at least 3 of 4; Gate 1b: |k - r| / r <= 0.20 on at least 3 of 4. Huawei and CSL 4, 6 are reported without a gate.
- If Stage 1 fails: stop; negative result.
- Stage 2 (validation, only if Stage 1 passes): eight fresh simulated logs (generator of G21, 24V and 25V topology, expert DAG as generator and 30% perturbed generator, seeds 10 and 11), OTH fitted as in G13.
  Gate 2: mean F1 against the generating graph >= 0.80 on both networks and for both generators, and >= the mean F1 of OTH at k = r minus 0.05 (the hybrid must not lose much against the oracle-size ranking).
- A method claim requires both stages.

## G25 stage 1 result (2026-11-21; work/G25/G25_STAGE1.md)
- CSL 1, 2, 3, 5: hybrid own-graph F1 0.680 / 0.705 / 0.642 / 0.797 against converged THP 0.738 / 0.783 / 0.751 / 0.721; sizes 159 / 219 / 97 / 138 against r = 97 / 150 / 65 / 93 (THP: 166 / 218 / 108 / 165). Gate 1a: 1/4; Gate 1b: 0/4. **Stage 1 FAILS -> stop; no Stage 2.**
- Huawei (no gate): hybrid 0.305 / 0.187 / 0.187 against THP 0.523 / 0.352 / 0.266. CSL 4, 6: 0.282 / 0.093 against 0.284 / 0.031.
- Reading: on the model-matched simulator the count skeleton has precision 0.99-1.00, on the third-party datasets 0.54-0.67 with sizes close to THP's. Count-based and timing-based selection both include the same order of magnitude of pairs beyond the CSL reference graphs,
  so those pairs reflect dependence that is present in the CSL logs and absent from their reference graphs (or from our one-hop topological model), not a defect of one selection rule.
- Three attempts at a reference-free complete estimator (G23, G24, G25) have now failed their pre-specified gates; none was modified after its result.

## Corrections after an internal review of draft v22 (2026-11-21)
- G24: the conditional Poisson statement is an approximation, not a consequence of the Hawkes model. Given only the number of parent events in a window, the child count is slightly over-dispersed because the number of children that fall inside the window depends on when the parents occurred
  (edge effect of order delay / H, about 7% at H = 600 s and mean delay 40 s). TCCM is therefore a Poisson working model (quasi-likelihood), and same-window regression cannot by itself give direction. The manuscript wording is corrected.
- G25: as pre-registered, the hybrid applies no acyclicity repair; 8 of the 9 hybrid graphs contain a directed cycle. Exploratory check (G25_DAG_CHECK.py): a DAG-constrained orientation changes F1 on 18V (0.305 -> 0.286) and 25V (0.187 -> 0.159) and nowhere else. The negative conclusion is unchanged.
- The reading of the extra pairs on CSL is narrowed: they may reflect dependence absent from the reference graphs or dependence that one-hop models pick up indirectly (model misspecification); the two are not separated.

## Corrections after a self-audit of the final draft (2026-11-21)
No new experiment and no change of any number. Wording only:
- The statement that no estimator agrees with the microwave expert graph better than converged THP is restricted to matched graph size. At other sizes it does not hold everywhere: SHP's own graph on 18V scores 0.527-0.564 against 0.523 for THP; at k = r SHP (0.37, 24V) and OTH/SHP (25V) exceed THP's own-graph F1; after removing re-raised alarms SHP exceeds THP on 18V and 25V; on the second training period OTH at k = r exceeds THP on 25V (0.324 vs 0.312). These values were already in the tables.
- The G10 outcome is stated as "THP strongest on microwave; SHP on a par on 18V".
- The conditional randomisation test of the OCC audit and its calibration are listed as exploratory in the status table (added during review of drafts, not pre-specified).
- Terminology unified ("pre-specified", "parent-first share"); the resolvent in the dispersion section is written Psi to avoid a clash with the reference graph R; Figure 3 labels changed accordingly.

## Calibration of the OCC order tests repeated with 100 replicates (2026-11-21)
- Bug fixed in occ_audit.py: the Benjamini-Hochberg step raised an error when no test was rejected (never the case in the first 10 calibration replicates or on the Huawei logs). Now nothing is flagged in that case. The three Huawei reports were regenerated and are identical to the stored ones.
- occ_calibration.py with 100 replicates per condition (seeds as before, so the first 10 replicates are the earlier ones). Conditional randomisation test, level 1%: 33/3922 = 0.84% (independent Poisson, unequal rates; 95% interval 0.58-1.18%), 41/4000 = 1.03% (common bursts; 0.74-1.39%), 39/3885 = 1.00% for the non-planted pairs of the planted condition; planted pair detected in 100/100.
  Plain binomial test against 0.5: 9.1% and 77.4%. Rate-matched binomial of the earlier draft: 83.3% and 87.1%. The values from 10 replicates (0.8%, 1.5%; 7%, 78%) are replaced in the manuscript. Intervals treat pairs as independent; the replicate-level standard errors are 0.15-0.20 percentage points.

## Figures redrawn (2026-11-23)
All five figures were redrawn at final size with one shared style (work/figstyle.py: 7 pt sans-serif, embedded TrueType fonts, colour-blind-safe palette). No number changed. Figure 2 gained a second panel (edges of the current THP graph that are and are not in the expert graph, from the same ITER_CURVE_18V.csv). 600 dpi PNG copies are in paper/figs_600dpi.
- 2026-11-23: G13_SIM.py was run twice in a clean environment; the 40 generated files are identical between runs. Their SHA-256 values are stored in work/G13/SIM_SHA256.txt.
- 2026-11-23: clean-environment check. In a fresh Python 3.11.18 environment built from requirements.txt (numpy 1.26.4, pandas 2.2.3, scipy 1.13.1, jax 0.4.30), reproduce_light.sh passed: theory checks ran (THEORY_CHECKS.md identical; THEORY_CHECKS_V3.md differs only in a rounding error, 2.3e-15 instead of 1.3e-15), the 40 G13 files match their checksums, and the three OCC reports are identical to the stored ones (per-edge tables agree to 1e-15).
- 2026-11-25: wording only. The Discussion no longer states as a fact that propagation delays on the wireless network are long relative to reporting offsets; neither quantity was measured. Author list extended to ten (see manuscript).
- 2026-11-25: final read-through before submission, wording only: "significantly forward" -> "parent-first" in Section 6.2; the edge subset of Remark 2 renamed F (R is the reference graph); Table A1 cited in the text; paragraph breaks restored in Sections 5.3 and 6.6.
- 2026-11-25: three references on labelled network intrusion detection added to Related Work with one sentence (contrast with alarm RCA, which has no incident labels). Reference list now has 28 entries.
- 2026-11-25: manuscript moved to the current MDPI LaTeX class (v6.0 layout, December 2025) supplied by the authors; no change of content. Page count 27 in the new layout.
- 2026-11-25: figures restyled once more (muted blue, rust, teal palette; Figure 3 as three stacked panels; Figure 1 redrawn as a data-flow architecture with numbered steps and the 24V results in the report panels). No number changed.
- 2026-11-25: Figure 1 redrawn again (larger type; the reference graph is a bar on the left so that no connecting lines cross). No number changed.
- 2026-11-25: Figure 1: inputs moved inside the lanes and the reference graph enters each lane through a marked port, so that no line crosses a frame unmarked. No number changed.
- 2026-11-25: Figure 1 redrawn after a review of journal figure guidelines (text 5-7 pt, lines at most 1 pt, borderless tinted zones, no rotated text, no long connectors: the reference graph is drawn below the step that uses it). No number changed.
- 2026-11-25: Figure 1: the report panels now plot the stored audit output for 24V (occ_examples/occ_24V_order.csv, occ_24V.json, occ_24V_ceiling.csv) instead of summary boxes; input labels shortened; caption extended accordingly. No number changed.
- 2026-11-25: Audit of Figure 1 against the stored 24V output: all plotted values match (73 testable edges, 22/27/24; cap 20 gives 2*20/(20+137) = 0.255; converged run 80 iterations, F1 0.352; interval 0.225-0.479 at overlap 0.9). Caption now states that the interval is the 99% block-bootstrap interval; text below 5 pt and lines above 1 pt removed from the figure.
- 2026-11-25: Figures 2-5 simplified for a general reader (plain-language axis and panel titles, direct labels in place of legends in Figures 4 and 5, internal experiment codes removed from panel titles); captions adjusted. Data and numbers unchanged.
- 2026-11-25: Figure 5 redrawn as one row per dataset: selected size as a share of the reference size on a linear axis, with "k of r" printed for each dataset (same G16 and G18 result files; no number changed). Caption rewritten accordingly.
- 2026-11-25: Figure 1 gained panel (a), an illustration with invented episodes (not data) of the question behind the audit: logged order of two alarm types against the expert edge. The architecture is now panel (b). Caption states that panel (a) is not data. No number changed.

## Pre-registration G26: combined artefacts and more seeds (written 2026-12-22, before running; in response to review)
- Reason: reviewers noted that G8 tested each departure from the OTH model at one severity, with no combined condition, and that G7, G8, G8b and G8c used two to five seeds without intervals.
- Generator: the G8 generator (real DAG and topology, real 3-day volume, offsets U[-B_hat, B_hat], exponential delays with mean 40 s), OTH with offsets and the same fixed settings as G8. Seeds 300-309 (new, disjoint from 0-2, 100-102 and 200-204). Networks 24V and 25V. Metric: F1 at k = |E| against the expert DAG; for rows with a perturbed generator also F1 against the generating graph at k = |generating graph| and the overlap.
- Part A (combined artefacts, no DAG mismatch): all four artefacts of G8 at once (bursty immigrants, lognormal delay kernel, 1 s timestamp resolution, repeated alarms), generator graph = expert DAG. Also the base condition with the same seeds, as reference.
- Part B (combined artefacts plus mismatch): the same four artefacts with 30% of expert edges reversed and 30% replaced.
- Part C (more seeds for the dose-response of G8b/G8c): no repeated alarms, p in {0.15, 0.30, 0.45}, seeds 300-309.
- Decision rule (descriptive, no method claim depends on it): the four artefacts jointly explain the real-data gap if the mean F1 against the expert DAG of Part A is at most 0.40 on both networks (the real OTH values at k = |E| are 0.17-0.35); if it stays at 0.80 or above they are not sufficient jointly. Intervals: mean with a 95% bootstrap interval over seeds (10 000 resamples) and the range.

### G26 outcome (recorded 2026-12-22, after the run)
- Decision rule: part A mean F1 against the expert DAG was 0.65 (24V) and 0.62 (25V): neither at most 0.40 nor at least 0.80, so the artefacts together do not by themselves reproduce the real scores. Part B (artefacts plus 30% wrong reference): 0.39 and 0.40 against the expert DAG, 0.82 and 0.81 against the generating graph. Part C ten-seed dose-response agrees with G8b. All 120 runs completed; results in work/G26_results.csv. The base condition was run with the same seeds as part A.

## Pre-registration G27: measured reporting grid per alarm type (written 2026-12-23, before the test below was run)
- Reason: reviewer 3 notes that offsets and delays are never measured. If a type is reported on a polling grid of period P, its logged time is its physical time rounded up to the grid, which adds a mean offset of about P/2 for that type. A grid is a property of the log that can be detected without any causal graph.
- Disclosure: before writing this entry a quick exploratory scan (chi-square of start times modulo P, no null calibration) was run on all three networks; it showed concentration for a few types (18V types 14 and 17; 24V types 12, 13, 14; 25V types 1 and 3) but is confounded by bursts and duplicates, hence the calibrated null below. The set of periods was fixed after that scan.
- Test A (grid detection): for every alarm type with at least 500 events and each P in {10, 15, 30, 60, 300, 900} s, the statistic is chi2 of (start_timestamp mod P) against uniform. Null: episodes (gap 600 s for 18V, 60 s for the microwave networks, as in the OCC audit) are shifted as wholes by independent integer U{0..P-1} and the statistic recomputed, 999 draws. A type has a measured grid if the null p-value is at most 0.05/(types x 6 periods) for some P (Bonferroni).
- Test B (direction prediction, only if at least 3 reference edges have exactly one gridded endpoint on at least one network): a gridded type is expected to log later than ungridded ones. For testable reference edges with exactly one gridded endpoint, the prediction is: if the parent is gridded the verdict is more often child-first, if the child is gridded it is more often parent-first. Statistic: Fisher exact test on the 2x2 table (gridded endpoint = parent or child) x (verdict child-first or not child-first), pooled over the three networks, one-sided, alpha 0.05, using the uncorrected binomial verdicts of the OCC audit.
- Decision rule: if Test A finds no gridded type, or Test B is not significant, the manuscript reports the negative result. No claim that the offsets are measured is made unless both pass. Results are reported whatever they are.

### G27 amendment 1 (2026-12-23, after a first run of the script and before the rerun)
- The first run used 999 null draws, whose smallest possible p-value (0.001) is above the Bonferroni threshold 0.05/(types x 6 periods) of about 0.0005, so no type could be declared gridded whatever the data; this is an error in the design above, not a result. The first run's type-level output is kept as G27_first_run_typetest.csv. Amendment: 9999 null draws (smallest p 0.0001), everything else unchanged, same seed. In the first run several type-period cells had an observed statistic above all 999 null draws.

## Pre-registration G28: known offsets injected into the real logs (written 2026-12-23, before any G28 run)
- Reason: reviewer 3 asks for a case with known offsets; reviewers 1 and 3 ask for a link between Theorem 1 and the data. The logs carry no measured offsets (G27 failed), so known per-type offsets are added to the real timestamps. Everything else in the log is real.
- Data: training periods as in G5 (18V 120 days; 24V and 25V 3 days). Offsets are whole seconds added to the start time of every alarm of a type.
- Part A (18V, where logged order is reliable at baseline: 17 parent-first and 2 reversed of 19 testable edges).
  - Random offsets: o_v uniform on the integers in [-B, B], B in {30, 120, 600} s, seeds 400-404.
  - Constructed offsets (the shift of Theorem 1 with the longest-path index tau of the expert DAG, depth D): o_v = round(B (D - tau(v)) / D), so causes are delayed more than effects; B in {30, 120, 600} s; one log per B.
  - Measures per log: (i) OCC order check with the settings of the paper (gap 600 s, 20 untied co-occurrences, binomial p < 0.01) on the 19 baseline-testable edges; (ii) converged THP (gCastle 1.0.4 TTPM, delta 0.1, max_hop 0, BIC, cap 300): F1 against the expert DAG and the share of expert edges present in the expert direction among those present in either direction; (iii) OTH with and without offsets at k = 38 as in G5: F1, direction accuracy over expert edges, and for the offset version the Pearson correlation and RMSE between the injected offsets and the change in the estimated offsets relative to the fit on the unshifted log (both centred).
  - Predictions. P1: under the constructed shift the number of parent-first verdicts falls with B and at B = 600 s reversed verdicts outnumber parent-first ones. P2: under the constructed shift at B = 600 s the F1 of converged THP falls by at least 0.10 below its baseline 0.523. P3: OTH with offsets recovers the injected offsets (Pearson r at least 0.9 in every log of Part A) and its F1 stays within 0.05 of its baseline in every log, while the no-offset version loses more than 0.05 in at least one constructed log.
- Part B (24V and 25V, OTH only because converged THP takes hours there): random offsets with B in {30, 120} s, seeds 400-402; prediction P4: Pearson r at least 0.9 between injected and recovered offsets in every log.
- Reading, fixed in advance. P1 and P2 passing shows on real alarms that per-type offsets of that size reverse the logged order and mislead an order-based learner, as Theorem 1 says they can. P3 and P4 passing shows that the offset-aware probe measures per-type offsets on these logs when they are present; they do not show that its baseline estimates are the true offsets, since by Theorem 1 those are identified only through the Hawkes form. Any failing prediction is reported as such.
- Correction (2026-12-23, after the baseline row of G28 Part A only): the 18V baseline has 39 testable edges, of which 17 are parent-first, 2 reversed and 20 without reliable order; "19 testable" above should read "19 with a reliable order among 39 testable". The order check of G28 is applied to the 39. Nothing else changes.
- Compute amendment to G28 Part B (2026-12-23, after the baseline and one shifted row of 24V, about 12 minutes per row in the sandbox): the no-offset OTH fit, which P4 does not use, is skipped in Part B, and the two networks are run as separate processes. The first partial output is kept as G28_B_partial_first_run.csv. Design, seeds and prediction are unchanged.

### G28 outcome (recorded 2026-12-23, after all runs)
- Part A (19 logs). P1 holds: constructed shift, parent-first / reversed = 17/2 (baseline), 9/9 (30 s), 2/14 (120 s), 2/17 (600 s). P2 holds: converged THP F1 0.523, 0.241, 0.078, 0.146. P3 fails: Pearson r >= 0.9 in 1 of 18 logs; OTH F1 within 0.05 of baseline in 13 of 18; the no-offset version loses more than 0.05 in all three constructed logs.
- Part B (12 logs). P4 fails: r >= 0.9 in 1 of 6 logs on 24V and 5 of 6 on 25V.
- Exploratory follow-up written after Part A (G28_EXPL_OFFSETS.py): per-type regression of recovered on injected offsets, slope 0.97 at 30 s and 0.43 at 120 s on 18V.

## Pre-registration G29: other estimators and a finer grid under the injected offsets of G28 (written 2026-12-23, before any G29 run)
- Reason: G28 used one order-based learner (THP). A reader will ask whether the collapse is specific to THP, where between 0 and 30 s it starts, whether an offset-invariant statistic (Proposition 5) is unaffected on real alarms, and how large the logged lags are.
- Data and offsets: 18V training period and exactly the injected logs of G28 Part A, plus the constructed shift at B in {10, 15, 60} s (THP, OTH and order check as in G28).
- Estimators added on every log (G28 logs and the three new ones): (a) the lagged-correlation rule that approximates the patent baseline (code of G12_CHEAP, 300 s windows per device): F1 at k = r and direction accuracy over expert edges; (b) pooled integrated cumulants (NPHC code of G12_CHEAP, H = 300 s): F1 at k = r, and the Pearson correlation between the entries of the fitted kernel-integral matrix on the shifted log and on the unshifted log.
- Lag measurement (descriptive, unshifted log): for the 17 edges that are parent-first at baseline, the lag between the first occurrence of parent and child in an episode (child minus parent), pooled median, 90th percentile, and share within 30 s.
- Predictions. P5: the direction accuracy of the lagged-correlation rule is below 0.5 under the constructed shift at 120 s. P6: for the cumulant estimator, in every log with B at most 120 s the F1 at k = r is within 0.05 of its baseline and the correlation of the fitted matrix with the baseline matrix is at least 0.9 (offset invariance holds only for offsets small against H, so 600 s is reported without a prediction). All outcomes are reported.

### G29 outcome (recorded 2026-12-23, after the run)
- Constructed shift, B = 0, 10, 15, 30, 60, 120, 600 s: parent-first / reversed 17/2, 13/5, 10/7, 9/9, 7/11, 2/14, 2/17; converged THP F1 0.523, 0.340, 0.336, 0.241, 0.170, 0.078, 0.146; lagged-correlation rule 0.364, 0.306, 0.263, 0.222, 0.162, 0.104, 0.092.
- P5 holds formally (direction accuracy 0.072 at 120 s) but is uninformative, because the rule's direction accuracy is already 0.261 on the unshifted log (unscored pairs count as wrong); the manuscript reports its F1 instead.
- P6 fails: cumulant F1 within 0.05 of baseline in 12 of 15 logs with B <= 120 s, matrix correlation >= 0.9 in 7 of 15.
- Lags on the 17 parent-first edges: n = 2200, median 34 s, 90th percentile 452 s, 31% within 30 s, per-edge medians 7 to 622 s.
- Note: the first launch of the script was killed by the sandbox after one shifted log and rerun unchanged; the output file name was 'unused.csv_results.csv' because of a variable clash and was renamed.

## Pre-registration G30: injected offsets on the third-party CSL datasets (written 2026-12-23, before any G30 run)
- Reason: G28 and G29 use one log of one vendor. CSL 1, 2, 3 and 5 are third-party logs on which the logged order is reliable (no reversed reference edge in G12), so the same test can be repeated there.
- Data: fitting halves of CSL 1, 2, 3, 5 as in G12. Offsets as in G28: constructed (longest-path index of the reference DAG) with B in {30, 120} s; random uniform on [-B, B] with B = 30 s, seeds 400 and 401. Four shifted logs and the unshifted log per dataset.
- Measures: order audit of G12 (forward / reversed / ns counts over reference edges); converged THP with the G12 settings (max_hop 1, delta 0.1, BIC, cap 300): F1 of its own graph and of its top-r... own graph only; OTH with the G12 setting selected there (beta = 1/30 s, l1 = 1e-3, consistent compensator) with and without offsets: F1 at k = r, and for the offset version the correlation between injected and recovered offsets.
- Predictions. P7: on at least 3 of the 4 datasets the number of forward verdicts under the constructed shift at 120 s is below half of its baseline value. P8: on at least 3 of the 4 datasets the F1 of converged THP under the constructed shift at 120 s is at least 0.10 below its baseline. P9: OTH with offsets stays within 0.05 of its baseline F1 in every shifted log. All outcomes are reported; if a dataset cannot be completed for compute reasons this is stated.
- Clarification to G30 (2026-12-23, before any full run; a smoke test on a quarter-day subsample of CSL 1 with a THP cap of 3 iterations was run only to check that the script executes): the THP measure is the F1 of its own graph.

## Pre-registration G31: Proposition 1 applied to the logs as a conditional certificate (written 2026-12-23, before it was computed)
- Reason: reviewer 3 notes that Proposition 1 is not applied to the logs. G6 applied it with nearest-event pairing and failed. Here it is applied with episode pairing and as a conditional statement: if an operator can bound the reporting offsets by B, which logged orders does Proposition 1(i) establish?
- Computation (descriptive; no test of a hypothesis): for each testable reference edge and each B in {5, 10, 15, 30, 60, 120} s, take the lags between the first occurrences of parent and child in an episode (episodes as in the OCC audit; 18V gap 600 s, microwave 60 s within topology components). The edge is "order-certified at B" in the parent-first direction if the exact one-sided 95% lower confidence bound of the share of lags above 2B exceeds 0.05, and in the child-first direction if the same holds for lags below -2B. The 5% allowance is for pairing errors and noise, which Proposition 1 excludes by assumption (A1, A2); the result is conditional on that allowance and on the bound B.
- Reported: per network and B, the number of testable edges certified parent-first, certified child-first, certified in both directions (which contradicts a single per-type offset pair with bound B and signals pairing error or a relation that is not one edge), and not certified.

### G31 outcome (recorded 2026-12-23)
- At B = 10 s: 18V 37 of 39 testable edges certified in both directions (1 parent-first only, 1 child-first only); 24V 49 of 73 (11, 7); 25V 73 of 105 (16, 11). At B = 60 s: both directions 27, 9, 6. The conditions of Proposition 1 (single incident per pair) do not hold with episode pairing; no certificate is claimed. Full table in work/G31_results.csv.

## Pre-registration G32: controls for the injected-offset experiment (written 2026-12-23, before any G32 run)
- Reason: two questions a reader of G28/G29 will ask. (a) Is the collapse of THP caused by the direction of the offsets or by any perturbation of the timestamps? (b) Is it specific to the THP kernel setting (delta = 0.1) used throughout?
- Data: 18V training period, as in G28.
- Control (a), aligned shift: o_v = round(B tau(v) / D), so effects are delayed more than causes (the opposite of the constructed shift), B in {30, 120} s. Measures as in G28 (order check, converged THP, OTH with offsets). Prediction P11: the number of parent-first verdicts is at least 17 and the F1 of converged THP is not more than 0.05 below its baseline 0.523 at both B.
- Control (b), kernel setting: converged THP with delta in {0.01, 1.0} on the unshifted log and under the constructed shift at 30 s. Prediction P12: for each delta the F1 under the constructed shift is at least 0.10 below the F1 of the same delta on the unshifted log.
- All outcomes are reported.

## Pre-registration G33: replication of the injected-offset experiment on the second period of 18V (written 2026-12-23, before any G33 run; G32 control (a) at 30 s and one kernel baseline were known)
- Reason: G28/G29 use one training period. The second period of 18V (day 120 onwards, the test period of the main protocol, used as training data in the swapped-split robustness run) is disjoint in time and gives a replication on independent alarms of the same network.
- Data: 18V alarms from day 120 on. Conditions: unshifted; constructed shift at B = 30 and 120 s; random offsets at B = 30 s, seeds 400 and 401. Measures as in G28: order check on the edges testable in the unshifted second-period log, converged THP (same settings), OTH with offsets at k equal to the edge count of converged THP on the unshifted second-period log.
- Predictions. P13: under the constructed shift at 120 s reversed verdicts outnumber parent-first verdicts. P14: the F1 of converged THP under the constructed shift is at least 0.10 below its unshifted value at both 30 and 120 s. All outcomes are reported.
- G33 run note (2026-12-23): the sandbox restarted after the unshifted and the two constructed logs were finished; their rows are kept (G33_part1.csv). The two random logs were then run by the same script with the option --resume, which skips the finished conditions and takes k = 47 from the saved unshifted row. Nothing else changed.

### G32 outcome (recorded 2026-12-23)
- (a) Aligned shift: parent-first / reversed 19/1 at 30 s and 21/0 at 120 s; converged THP F1 0.584 at 30 s and 0.419 at 120 s. P11 holds at 30 s and fails at 120 s (THP 0.104 below baseline).
- (b) Kernel setting: delta 0.01, F1 0.459 unshifted and 0.267 under the constructed shift at 30 s; delta 1.0, 0.436 and 0.215. P12 holds.

### G33 outcome (recorded 2026-12-23)
- Second period of 18V (23,515 alarms, 55 testable edges): parent-first / reversed 22/5 unshifted, 13/14 (constructed 30 s), 7/20 (constructed 120 s), 16/10 and 17/10 (random 30 s). Converged THP F1 0.621, 0.248, 0.147, 0.474, 0.492. OTH with offsets at k = 47: 0.431, 0.431, 0.379, 0.431, 0.397. P13 and P14 hold.
- Compute amendment to G30 (2026-12-23, before any G30 result): the server was not reachable, so G30 is run in the sandbox (2 cores). (i) The order audit and, added now, the lagged-correlation rule of G12_CHEAP (F1 at k = r) are computed for all four datasets and all five conditions, since they need no model fit; the logged lags on the forward edges are reported as in G29. (ii) Converged THP is run for the unshifted log and the constructed shift at 30 and 120 s (the two random logs are dropped for THP), on the datasets in the fixed order 3, 1, 2, 5 as far as compute allows; datasets not completed are stated. (iii) OTH (about 40 minutes per fit on a server) is run only if time remains, in the same order. P7 is evaluated on all four datasets; P8 on the datasets completed, and is reported as not evaluable if fewer than three complete; P9 likewise.

### G30 outcome, part (i) (recorded 2026-12-23); parts (ii) and (iii) not completed
- Order audit, forward / reversed verdicts over reference edges, unshifted -> constructed 30 s -> constructed 120 s: CSL 1 48/0 -> 37/0 -> 7/11; CSL 2 89/0 -> 48/1 -> 3/46; CSL 3 43/0 -> 35/0 -> 2/13; CSL 5 88/0 -> 53/1 -> 0/76. Random 30 s (two seeds): forward 35-35, 57-64, 32-37, 50-68; reversed 1-2, 7-10, 1-3, 6-25. P7 holds on all four datasets.
- Lagged-correlation rule, F1 at k = r, same order of conditions: CSL 1 0.278, 0.258, 0.103; CSL 2 0.387, 0.333, 0.107; CSL 3 0.354, 0.292, 0.062; CSL 5 0.355, 0.312, 0.000.
- Logged lags on forward edges (first occurrences per device and 300 s window): medians 14, 13, 8, 9 s; 90th percentiles 93, 83, 77, 53 s.
- Part (ii): converged THP was started on CSL 3 and CSL 1 and stopped, because one search iteration took more than 11 minutes in the sandbox (about 100 iterations per run). No THP or OTH result exists for G30; P8 and P9 are not evaluable. They remain to be run on a server with G30_CSL_INJECT.py.
- G30 server note (2026-12-23, after part (i) and before any THP or OTH result): the server became reachable. Parts (ii) and (iii) are run there with G30_CSL_INJECT.py as originally pre-registered (all five conditions, THP and OTH with and without offsets, four datasets), which supersedes the reduced plan of the compute amendment. The pinned environment of the main runs is used (gCastle 1.0.4, jax 0.4.30, numpy 1.26.4).

### G27 outcome (recorded in this file 2026-12-23, after G28-G33; the outcome had been written into the released copies of this protocol right after the rerun and was missing here)
- Test A: six gridded types (18V: 1, 24V: 3, 25V: 2). Test B: among 33 testable edges with exactly one gridded endpoint, parent gridded 1 child-first of 21, child gridded 4 of 12; one-sided Fisher p = 0.997 (prediction not supported); two-sided p = 0.047 (not pre-specified). By the decision rule the manuscript makes no claim that offsets are measured.
- Correction to the G28 outcome (2026-12-23, found by NUMBER_AUDIT.py): Part B, r >= 0.9 in 0 of 6 logs on 24V (the largest value is 0.8999) and 5 of 6 on 25V, i.e. 5 of 12, not 6 of 12. The range of converged THP under random offsets at 120 s is 0.13-0.37.
- Audit note (2026-12-23): NUMBER_AUDIT.py recomputes 90 values of the revision experiments from the result files and searches them in the manuscript source; after the corrections above all are found.
- G30 server run note (2026-12-23): the first launch ran 8 jobs in parallel and exhausted the server memory; two CSL 5 jobs were killed by the operating system before producing any output. All G30 jobs were stopped (no result file existed) and relaunched with 3 in parallel, same script and order. Logs of the first launch are kept on the server.
- G30 server run note (2026-12-23, evening; no G30 result yet): converged THP on the CSL logs advances at about 2 to 7 search iterations per hour on the server (graphs of 108 to 218 edges are expected, as in G12), so a single run takes from about one to several days. Four more workers were started with the same script; a lock file per (dataset, condition) was added to the script to prevent duplicate runs, and nothing else was changed.

## Pre-registration G34-G36: anticipated second-round questions on the injected-offset experiment (written 2026-12-23, before any of these runs)
- G34 (descriptive robustness, no fits). (a) The order check of G28 (unshifted and constructed shift at 10, 30, 120 s) is recomputed with episode gaps of 300 and 1200 s instead of 600 s, and the median logged lag on the parent-first edges likewise. (b) The linear programme of the scale remark is recomputed with reversed sets defined at binomial p < 0.05 and p < 0.001 instead of p < 0.01. (c) The edge counts of converged THP in every G28/G29/G32/G33 log are reported, to show whether the loss of F1 comes from a change in graph size.
- G35 (a third order-based learner, and the microwave networks). SHP, official code with the settings of G10 (decay 0.22, regularisation 0.3, BIC, time interval 5 s), on the training periods of 18V, 24V and 25V: unshifted; constructed shift at 10, 30, 120 s; aligned shift at 30, 120 s; random offsets within 30 and 120 s, seeds 400-404. Measure: F1 of its own graph against the expert DAG. Prediction P15: on 18V the F1 under the constructed shift at 30 s is at least 0.10 below the unshifted value. On 24V and 25V, where the logged order is already unreliable, no threshold is set; the direction of the change is reported.
- G36 (more seeds). Converged THP on the 18V training period with random offsets within 10 s (seeds 400-419) and within 30 s (seeds 405-419, added to the five of G28), settings of G28. Reported: mean and 95% bootstrap interval of F1 over the 20 seeds per B. Prediction P16: the upper end of the interval at 30 s is below the unshifted 0.523.

### G34 outcome (recorded 2026-12-24)
- (a) Episode gap 300 / 600 / 1200 s: parent-first / reversed on the unshifted log 19/3, 17/2, 14/3; under the constructed shift at 10 s 15/5, 13/5, 11/5; at 30 s 11/9, 9/9, 8/7; at 120 s 6/12, 2/14, 2/13. Median logged lag on the parent-first edges 34 s at every gap.
- (b) Scale check: reversed-set size and rho* at p < 0.05, 0.01, 0.001: 24V 25 and 3.0, 24 and 3.0, 14 and 2.0; 25V 33 and 3.0, 27 and 2.0, 20 and 2.0.
- (c) Converged THP has 38 edges on the unshifted log, 39 under the constructed shift at 30 s, 33 at 120 s, 27 at 600 s; 38-42 under random offsets at 30 s.

### G35 outcome (recorded 2026-12-24; run on the server with the official SHP code, 48 logs)
- 18V: SHP F1 0.527 unshifted; constructed 10 / 30 / 120 s 0.400, 0.243, 0.122; aligned 30 / 120 s 0.514, 0.239; random 30 s mean 0.324 (0.216-0.438), 120 s mean 0.224 (0.168-0.295). P15 holds (loss 0.284 at 30 s).
- 24V: 0.296 unshifted; constructed 0.131, 0.057, 0.116; aligned 0.347, 0.302; random 30 s mean 0.209 (0.145-0.247), 120 s mean 0.200 (0.131-0.257).
- 25V: 0.245 unshifted; constructed 0.112, 0.105, 0.127; aligned 0.416, 0.369; random 30 s mean 0.244 (0.218-0.268), 120 s mean 0.213 (0.187-0.222).

### G36 outcome (recorded 2026-12-24)
- Random offsets within 10 s, 20 seeds: converged THP mean F1 0.442, 95% bootstrap interval [0.409, 0.475], range 0.280-0.566, below the unshifted 0.523 in 18 of 20 logs. Within 30 s, 20 seeds: mean 0.380 [0.349, 0.410], range 0.222-0.481, below 0.523 in 20 of 20. P16 holds. Note: the two processes were killed once by the sandbox after one log each and resumed by the same script.
- Audit note (2026-12-24): NUMBER_AUDIT.py now covers G34-G36 as well (129 values, all found); two rounding slips in the new SHP table were corrected before release.
- G30 interim note (2026-12-24 08:10, OTH fits only; no THP run has finished; nothing entered in the manuscript yet): unshifted logs CSL 1, 2, 3: OTH F1 0.979, 0.927, 0.985 with offsets and 0.979, 0.940, 0.985 without. Constructed shift at 120 s, CSL 1, 2, 3, 5: OTH with offsets 0.979, 0.933, 0.985, 1.000; without offsets 0.660, 0.433, 0.600, 0.376. Injected against recovered offsets (CSL 1, 2, 3): r = 1.000, 0.996, 1.000, RMSE 0.2, 3.3, 0.1 s. Three more workers were started (ten jobs running).
- G30 server note (2026-12-24 10:30): the three workers added at 08:10 (CSL 1, 3, 5, constructed 30 s) were stopped by me in their OTH phase after 2.2 h, before any result, because other jobs of the user had started on the server at the same time and memory was nearly exhausted (swap full, 3.4 GB available). No result existed for these three logs, their lock files were removed and they will be rerun from the start. The seven earlier jobs were not touched.
- G30 compute amendment (2026-12-24 14:15, written before the runs it describes): the THP fits hold every worker for days, so the OTH part of the eleven conditions without an OTH result (CSL 5 unshifted and constructed 30 s; CSL 2 constructed 30 s; the two random-offset logs of CSL 1, 2, 3, 5) is run now in separate processes by `G12/G30_OTH_ONLY.py`. That script is the first part of `G30_CSL_INJECT.py` up to the end of the OTH loop, unchanged (same data, offsets, seeds and settings), and writes `G30oth_ds<k>_c<i>.json`. No prediction, criterion or setting changes. The THP part is still run by the original script for all twenty conditions.
- Literature note (2026-12-24, not an experiment): Scopus and Web of Science (institutional access) were searched for 2025--2026 work with ten queries (alarm causal discovery; telecom alarm root cause; Hawkes identifiability and Granger; clock offset or timestamp error with event sequences; benchmark validity and imperfect expert graphs; works citing Trouleau et al. 2019 and 2021, THP, SHP, gCastle, TNPAR). No record stating the timing non-identifiability result of Theorem 1 was found; assessments rest on titles and abstracts, not full texts. Thirteen references were added to Section 2.
- Literature note 2 (2026-12-24): full texts were opened through institutional access and scanned in full for statements on timestamps, offsets, order assumptions, data and limitations: Li et al. 2025 (IoT-J), Chang et al. 2026 (IoT-J), Tian et al. 2026 (TDSC), Lv et al. 2026 (Photonics J.), Yuan et al. 2025 (TNNLS), Li et al. 2025 (CBASE), Liu et al. (Neural Networks 206), Fesokha and Subach 2026 (CEUR), Zhang et al. 2025 (CEP, author preprint). Not available in full: Yin et al. 2025 (Springer chapter, paywalled). Abstract only: Bonnet et al. 2025, Wang et al. 2026, Fabus et al. 2026. Two all-year searches restricted to top venues (NeurIPS, ICML/PMLR, ICLR, AAAI, KDD, UAI, JMLR, TPAMI, TNNLS, TKDE, statistics journals, IEEE TIT/TSP/TNSM/JSAC/ToN, INFOCOM, SIGCOMM) returned 12 and 1 records; the relevant ones are Trouleau et al. 2019 and 2021 and Achab et al., already cited.

### G30 outcome, part (iii): OTH (recorded 2026-12-25; part (ii), THP, still running)
- All twenty conditions (four datasets, unshifted and four shifted logs each) have an OTH result: nine from `G30_CSL_INJECT.py` (written before its THP stage) and eleven from `G30_OTH_ONLY.py` (compute amendment of 2026-12-24). Table: `work/G12/G30_oth_results.csv`; raw outputs in `work/G12/G30_oth_json/`.
- OTH with offsets, F1 at k = r, unshifted: CSL 1, 2, 3, 5 = 0.979, 0.927, 0.985, 1.000. In the sixteen shifted logs it is between 0.920 and 1.000, and the largest difference from the unshifted value of the same dataset is 0.007 (CSL 2). P9 (within 0.05 in every shifted log) holds.
- OTH without offsets: constructed 30 s 0.938, 0.873, 0.877, 0.968; constructed 120 s 0.660, 0.433, 0.600, 0.376; random 30 s 0.866 to 0.907, 0.780 to 0.813, 0.877 to 0.908, 0.742 to 0.925.
- Injected against recovered offsets (recovered minus the estimate on the unshifted log, both centred): correlation 0.982 to 1.000; RMSE 0.13 to 0.22 s (CSL 1), 1.05 to 3.33 s (CSL 2), 0.12 s (CSL 3), 0.05 to 0.13 s (CSL 5). This offset comparison was not part of P9; the pre-registration named the correlation as a measure without a threshold.
- Part (ii): no converged THP run has finished (the furthest, CSL 3 unshifted, is past 100 search iterations after 44 hours). P8 is not evaluable yet. Thirteen THP runs are in progress on the server.
- Manuscript: Section 6.3 and Table 2 now report the OTH part and state that the THP part is not finished.
- G30 compute amendment 2 (2026-12-25 11:10, written before the code it describes was run; no THP result of G30 exists yet). Finding: the converged THP runs do not finish because of how the gCastle 1.0.4 search is implemented, not because of an error in our scripts. In `ttpm.py` each search iteration evaluates every single-edge change, and for each change `_em` refits all N event types although the likelihood is a sum over child types and a change of edge j -> i alters only the terms of the columns whose parent set changed. One iteration therefore costs about N^2 x N node fits (N = 31 to 49), and one edge is added per iteration, so a graph of 108 to 218 edges needs days to months (measured: 35 to 183 minutes per iteration on the server at iteration 13 to 104).
- Change: `G12/G30_THP_FAST.py` runs the same search (same candidate list from `_one_step_change`, same acceptance rule: the first candidate with the highest score if it exceeds the current score, same EM update, stopping rule, penalty and settings max_hop 1, delta 0.1, epsilon 1, BIC, cap 300) but computes the per-child likelihood term with the unchanged EM loop of `_em` for one child and reuses it for every graph in which that child has the same parent set. The sum over children is taken in the original order. No model, setting, criterion or prediction changes.
- Validation required before any result is used: for every condition with a log of the original implementation, the sequence of scores per iteration printed by the fast version must equal the logged sequence of the original run to the printed precision over all logged iterations (CSL 3 unshifted has 104 logged iterations). If any score differs, the fast version is not used and this is reported.
- G30 fast-search validation, first result (2026-12-25 10:55): CSL 3 unshifted. The fast search converged after 110 iterations in 556 s with 108 edges and F1 0.7514; this equals the converged THP graph size and F1 of G12 for CSL 3 (108 edges, 0.751), and its score sequence is identical, digit for digit, to the 105 iterations logged by the original implementation (largest absolute difference 0.0). The original runs of the other conditions were stopped (their logs are kept as references for the same comparison); the original run of CSL 3 unshifted is left to finish as an end-to-end check.

### G30 outcome, part (ii): converged THP (recorded 2026-12-25), with the validation of compute amendment 2
- Validation. All twenty conditions were run with `G12/G30_THP_FAST.py` and converged (104 to 264 iterations, 307 to 2067 s each). For the thirteen conditions with a log of the original implementation the score sequences are identical over all logged iterations (1 to 105 iterations; largest absolute difference 0.0). The original implementation finished one run, CSL 3 unshifted, after 157,070 s: 108 edges, F1 0.7514, the same as the fast search (556 s). The four unshifted results equal the converged THP results of G12 (166, 218, 108, 165 edges; F1 0.738, 0.783, 0.751, 0.721). Seven conditions (the random logs of CSL 1, 2, 3, the two random logs and the unshifted log of CSL 5, counted with their absent or empty logs) have no reference sequence; they rest on the identity shown on the other thirteen.
- Results, converged THP F1 of its own graph, CSL 1, 2, 3, 5: unshifted 0.738, 0.783, 0.751, 0.721; constructed 30 s 0.664, 0.652, 0.625, 0.516; constructed 120 s 0.187, 0.143, 0.084, 0.047; random 30 s (two seeds) 0.491 and 0.506, 0.506 and 0.503, 0.580 and 0.503, 0.352 and 0.516. Graph sizes at 120 s: 171, 228, 101, 202 edges, of which 25, 27, 7, 7 are reference edges (97, 144, 65, 93 on the unshifted logs).
- P8 (F1 at least 0.10 below baseline under the constructed shift at 120 s on at least 3 of 4 datasets) holds on all four (differences 0.55, 0.64, 0.67, 0.67). With P7 and P9, all three predictions of G30 hold.
- Files: `work/G12/G30_thp_results.csv`, `work/G12/G30_thp_json/` (per-condition output with score sequence and graph; the output of the original implementation for CSL 3 unshifted is included).
- Note on comparison: THP is scored on its own graph (101 to 256 edges) and OTH on its first r pairs (r = 65 to 150), as pre-registered; the manuscript therefore reports counts of reference edges found, not only F1.
- Correction to the preceding entry (2026-12-25): the conditions with a reference sequence number eleven, not thirteen (CSL 1: three; CSL 2: three; CSL 3: three; CSL 5: two), and those without number nine (the eight random logs and CSL 5 unshifted), not seven. Counted from `G30_thp_results.csv` (column `compared`).
- Final-text note (2026-12-25, no result changed): for length, details of G29, G32, G33, G30 and the random-offset figures of the lag rule and SHP were moved from Section 6.3 to Appendix E, and Section 2 was shortened. Main text: 10,597 words (10,602 in the submitted version). NUMBER_AUDIT: 179 of 179 quoted values found; REVISION_EVIDENCE: all checks pass; PREREG_AUDIT: 39 experiments, 38 pre-specified.

### Corrections after an independent audit of the archive (2026-12-25, afternoon; no experiment was rerun)
- Time label of "G30 compute amendment 2". The label "11:10" in that entry is wrong; it was written by mistake. The entry was written at about 10:40 KST, before the fast script existed: the server file `G30_THP_FAST.py` has modification time 10:42:04, its first complete result (CSL 3 unshifted) 10:54:10, and the launch script 10:44:53. A twelve-iteration test run of the fast script on CSL 3 (compared with the original log, identical) was made between 10:42 and 10:45, after the entry and before the full runs; it is not mentioned in the entry and is recorded here. The order of entries in this file is not an independent time stamp; the file is internal and unregistered.
- G30 trace comparison, updated. The original implementation finished its run on CSL 3 unshifted at 11:51; its full score sequence (110 iterations) equals that of the fast search. Conditions with a sequence of the original: eleven (1 to 110 iterations); without: nine. The sequences of the original implementation are now in the archive (`work/G12/G30_original_traces/`, score lines extracted from the run logs). The four unshifted graphs equal the G12 graphs (checked by the auditor on the archived matrices).
- Rounding. `G30_thp_results.csv` stored F1 with four decimals; CSL 5 at 120 s is 0.04746 and was printed as 0.048 in Table 2. The file now has full precision and the table says 0.047.
- Offset error of G30. The RMSE reported for OTH is that of (estimate on the shifted log minus estimate on the unshifted log) against the injected offsets, both centred: 0.05 to 3.33 s. Without subtracting the unshifted estimate it is 0.83 to 4.74 s (new column `offset_rmse_single_fit_s`); the unshifted fits themselves return offsets with a root mean square of 0.86 to 3.29 s. The manuscript now states which quantity is reported and that it does not show recovery of unknown delays from one log.
- Remark 4 and G34. The ratio rho* is positive because the graph with exactly the child-first set F reversed has a directed cycle (both microwave networks, every set considered). The remark now states the offset reading (expert graph correct, offsets must exceed the delays on F and stay below those on the other edges) and says that a model with exactly F reversed is outside the acyclic class. The numbers are unchanged.
- Table 1. The Benjamini-Hochberg row is computed at q = 0.01 (the level of the test, `occ_audit.py` line 62), not 0.05 as the caption said. Caption corrected; counts unchanged.
- THEORY_CHECKS_V4, check 2. The forward model drew each increment from (0, M], so the delay on the shortcut edge 0 -> 2 exceeded M in 12,179 of 50,000 incidents. Increments are now drawn from (0, M/L] and the script asserts that the delay on every edge is in (0, M] (new line 2a: range 0.010 to 49.759). Checks 2 and 3 pass as before.
- Wording. At 10 s the order check has 13 parent-first and 5 child-first edges (17 and 2 before); the text said "reverses 5". The restarts of G19 vary F1 by up to 0.046 (24V), so "at most 0.04" became "less than 0.05". G34 is descriptive and has no decision rule; the sentence on pre-specification now says so. The twenty seeds at 30 s of G36 include the five of G28, as pre-registered; the text now says so.
- Second correction to Remark 4 (2026-12-25, after a further audit with a counterexample on the 24V and 25V graphs). The sentence "such offsets exist only if the smallest delay on the kept edges is at least rho* times the largest delay on F" was wrong as a necessary condition: the offset difference must exceed the delay of each edge of F and stay below the delay of each kept edge, edge by edge, so delays can differ between kept edges, and the ratio (smallest kept delay)/(largest delay on F) can be 1. What the linear programme does give: rho* is the largest ratio of F-edges to kept edges on a directed cycle of the graph with F reversed; summing the edge inequalities around that cycle shows that some kept edge must have a delay at least rho* times that of some edge of F (the auditor's examples have 3.1/0.9 and 2.1/0.9). Remark 4, the letter (R1.2) and the docstring of SCALE_CHECK.py now say this. Numbers unchanged. The scale check was added in the revision as a descriptive computation and has no pre-registration entry.
- Further wording: Section 1 now uses the same sentence on pre-specification as Section 5.1; Section 5.1 says that the expert graphs are also used to design the offset stress tests; Section 7 "within 0.04" became "within 0.05"; panel (b) of Figure 1 uses the labels of Table 1; REVISION_EVIDENCE.py finds the installed gCastle package instead of a local path.
- Final read-through of the built PDF (2026-12-25, 15:00; no result changed). Found and fixed: (1) Table A6 ran off the page, so its last six rows (G33, G32, G31, G29, G27 and the bootstrap row) were not visible in the PDF although present in the source; the table is now split over two pages. (2) The limitations still said that converged THP had been run on 18V only; it now names the four CSL datasets and says that converged THP was not run on the microwave networks. (3) Two sentences on OTH offsets "adding nothing" on the third-party datasets now say "unshifted". (4) "anonymised" removed from the description of the repository in Section 1.
- Third correction to Remark 4 (2026-12-25, after a further audit; descriptive, not pre-specified). The linear programme of SCALE_CHECK.py keeps every expert edge outside F in the expert order, including edges without a reliable order and untestable ones. That is a completion of the verdicts, not something the logs show. With only the significantly parent-first edges kept (`SCALE_CHECK_SUPPORTED.py`, new) the graph is acyclic on 24V and 25V for the binomial verdicts (22 kept, 24 reversed; 31, 27) and for those that also pass the conditional test with BH (13, 12; 14, 20), and the optimum is 0: per-type offsets can reproduce the supported verdicts with any positive delays, equal ones included. Remark 4 now gives both computations and calls the ratios 3.0 and 2.0 a statement under the completion. The heading in G34_ROBUST.py/.md was corrected to the same definition. Also: the abstract now says that the counts 12 of 73 and 20 of 105 satisfy both the binomial screen and the conditional test with BH; Section 6.3 states that constructed offsets are rounded to whole seconds and random offsets are integers; Figure 1(b) says "no reliable order".

## Pre-registration G37: OTH on the seeds of G36 (written 2026-12-25 15:45, before any of these fits)
- Purpose (R2.4): intervals across seeds for THP and OTH under the same conditions. G36 gives converged THP on the 18V training period under random offsets within 10 s (seeds 400-419) and within 30 s (seeds 400-419, of which 400-404 are from G28). G37 fits OTH with offsets on the same shifted logs, with the settings of G28 (function `oth_scores` of `G28_INJECT.py`, unchanged), and scores its top 38 pairs (the size of converged THP on the unshifted log), as in G28. For 30 s, seeds 400-404 are taken from `G28_A_results.csv` and not refitted.
- Reported: mean and 95% bootstrap interval (10,000 draws over seeds) of the F1 of OTH, and of the paired difference OTH minus THP per seed, for each B.
- Predictions. P17: the mean F1 of OTH stays within 0.05 of its unshifted value 0.336 at both sizes. P18: the paired difference OTH minus THP is negative at 10 s (interval below zero) and its interval at 30 s lies below +0.05, i.e. OTH is not better than converged THP under offsets of these sizes. Outcomes are reported whichever way they fall. Script: `work/G37_OTH_SEEDS.py`.

### G37 outcome (recorded 2026-12-25 16:10)
- Check before the runs: seed 400 at 30 s reproduces the G28 value (0.3364). 35 new fits, about 10 s each; table `work/G37_results.csv` (per seed: OTH, THP of G36/G28, difference).
- Within 10 s (20 seeds): OTH 0.344 [0.338, 0.350] (range 0.318 to 0.355), THP 0.442 [0.408, 0.475], paired difference OTH minus THP -0.098 [-0.132, -0.063]; OTH above THP in 2 of 20 seeds.
- Within 30 s (20 seeds, five from G28): OTH 0.340 [0.337, 0.344] (range 0.336 to 0.355), THP 0.380 [0.349, 0.410], difference -0.040 [-0.070, -0.008]; OTH above THP in 5 of 20.
- P17 holds (means within 0.05 of 0.336). P18 holds (interval below zero at 10 s; below +0.05, and in fact below zero, at 30 s): under random offsets of these sizes OTH is stable across seeds but remains below converged THP. The THP intervals differ in the third decimal from those of G36 because the bootstrap draws differ.

## Pre-registration G38: severity levels of each simulation artefact (written 2026-12-25 16:50, before any of these runs)
- Purpose (R1.4): G8 tested each departure from the model at one severity with three seeds. G38 tests each of the four artefacts alone at three severities with ten new seeds, so that the statement "no single artefact reproduces the real scores" is tested over a range and with intervals.
- Generator: the G8/G26 base generator (expert DAG as generating graph, real topology, real 3-day volume, exponential delays with mean 40 s, offsets U[-B̂, B̂]), 24V and 25V, 3 days, seeds 500-509 (rng seed 1000*(1+network index)+seed, as in G26). OTH with offsets, fixed settings, F1 at k = r against the generating (= expert) graph. Script `work/G38_LEVELS.py`.
- Conditions (one factor at a time; the middle level is the level of G8):
  1. bursty immigrants: lognormal hourly rate factor with sigma 0.75, 1.5, 2.25 (mean one);
  2. delay kernel: lognormal with median 40 s and sigma 0.75, 1.5, 2.25;
  3. timestamp resolution: timestamps floored to 1, 10, 60 s;
  4. re-raised alarms: every event repeated Poisson(m) times at U[0, 600] s later, m = 1, 3, 6, with the root rate divided by 1+m to keep the volume;
  plus the base condition on the same seeds. 13 conditions x 2 networks x 10 seeds = 260 fits.
- Predictions.
  - P19 (replication of G8 at the middle level): bursty, kernel and resolution keep mean F1 >= 0.80 on both networks; repeats is below 0.80 on both.
  - P20 (dose-response): for every artefact and network the mean F1 does not rise by more than 0.02 from one severity to the next.
  - P21 (main): no single artefact, even at its heaviest level, lowers the mean F1 to 0.42 or below on both networks (0.42 is what the 30 % reference mismatch alone gave in G26; the real scores are 0.17-0.35).
- Reporting: mean and 95 % bootstrap interval over seeds (10,000 draws) per cell; all three predictions are reported whether they hold or fail. If P21 fails for an artefact, the text will say that this artefact at that severity is by itself enough to reproduce the real scores, and the conclusion of Section 6.5 will be restricted accordingly.

## Pre-registration G39: how many expert edges bounded offsets can reverse (descriptive; written 2026-12-25 16:46, before it was computed)
- Purpose (R1.2, R2.1): Theorem 1 reverses every edge but needs offset shifts up to M times the longest path. G39 computes what a bounded shift can do on the three expert graphs.
- Definition. Let delays lie in [0, M] on every edge and let the shift h = o' - o between two explanations take values in an interval of width W. By the partial-reversal remark an edge set F is reversed if h_e - h_c >= M on F and h_e - h_c <= 0 on the other edges (the worst case, delays with infimum zero). Rounding h/M down shows that only q = floor(W/M) matters: Phi(q) = max over level maps l: V -> {0,...,q} of the number of expert edges (c,e) with l_e > l_c. The mixed graph is acyclic for every level map, and the new delays are at most (q+1)M.
- Computation: exact by integer programming (scipy milp) for q = 0,...,D on 18V, 24V and 25V; for q = 1 cross-checked by exhaustive enumeration of all 2^K level maps. Checks fixed in advance: Phi(0) = 0, Phi non-decreasing, Phi(q) = |E| exactly from q = D (longest path) on. A forward simulation (random incidents with delays in [0, M]) confirms for the optimal map at q = 1 and q = 2 that the logged times are unchanged, every reversed and every kept edge has a non-negative delay, and no delay exceeds (q+1)M.
- No prediction; the curve Phi(q)/|E| is reported as computed. Script `work/G39_BOUNDED_REVERSAL.py`.

### Correction to the time label of the G38 pre-registration (recorded 2026-12-25 16:53)
- The heading of the G38 pre-registration says "written 16:50". That label was an estimate and is wrong. The entry and the script were written in one step at 16:36 (file time of `work/G38_LEVELS.py`: 16:36:21); the script reached the server at 16:38:05 and the runs were started there at 16:38. A single-seed check of the base condition against G26 (seed 300, 25V: F1 0.9459 in both) was made at 16:36 before the launch; no G38 condition had been run when the entry was written. The G39 entry carries the clock time (16:46); its script was written at 16:46:04 and its results at 16:46:53.

### G38 outcome (recorded 2026-12-25 17:14)
- Runs: 20 processes on the server (one per network and seed), started 16:38. 259 of the 260 fits finished; table `work/G38_results.csv`. Deviation: for 24V, seed 507, bursty sigma 2.25 the fit was stopped by hand after 32 minutes at 13 GB of memory. In that log one hourly rate factor produced 120,505 of the 145,608 events in a single hour (median 47.5 per hour), and the pair count of the fit grows with the square of that. The other nine conditions of that seed were rerun in a second process (`--conds` without that cell); the cell bursty 2.25 on 24V therefore has nine seeds.
- Mean F1 against the generating graph [95 % bootstrap interval over seeds], 24V / 25V. Base 0.945 [0.934, 0.955] / 0.923 [0.893, 0.945].
  - bursty sigma 0.75, 1.5, 2.25: 0.928, 0.876, 0.810 / 0.927, 0.834, 0.747;
  - kernel sigma 0.75, 1.5, 2.25: 0.964, 0.937, 0.923 / 0.930, 0.898, 0.898;
  - resolution 1, 10, 60 s: 0.925, 0.720, 0.810 / 0.927, 0.686, 0.795;
  - repeats m = 1, 3, 6: 0.830, 0.669, 0.661 / 0.761, 0.636, 0.618.
- P19 holds: at the level of G8, bursty (0.876, 0.834), kernel (0.937, 0.898) and one-second resolution (0.925, 0.927) are at or above 0.80, repeats (0.669, 0.636) is below.
- P20 fails for resolution and holds for the other three artefacts: F1 is lower at 10 s (0.720, 0.686) than at 60 s (0.810, 0.795), a rise of 0.09 and 0.11 between the two coarsest levels. We did not predict this and do not have a tested explanation. The largest rise elsewhere is 0.000 (kernel, 25V).
- P21 holds: the lowest cell mean is 0.618 (repeats m = 6, 25V; lowest single log 0.520), above 0.42. No single artefact at these severities reproduces the real scores (0.17-0.35).

### G39 outcome (recorded 2026-12-25 17:19; computed 16:46, directly after the entry)
- Table `work/G39_results.csv`. All checks fixed in advance passed: Phi(0) = 0, Phi non-decreasing, Phi(q) = |E| exactly from q = D on (D = 8, 13, 13), integer programme equal to exhaustive enumeration at q = 1 (43, 92, 97), forward simulation at q = 1 and 2 (20,000 incidents each: logged times unchanged, smallest delay 0, largest delay below (q+1)M).
- Phi(q) for q = 1, 2, 3, 4, 5: 18V (69 edges) 43, 54, 59, 62, 65; 24V (137) 92, 111, 120, 127, 129; 25V (148) 97, 119, 129, 135, 139. Shares: 62-67 % at q = 1, 78-81 % at q = 2, 86-88 % at q = 3. The last edge needs q = D in all three graphs (68, 136, 147 at q = D - 1).
- Reading: a shift between the two explanations as wide as one maximal delay already allows about two thirds of the expert edges to be reversed together, with new delays up to 2M. This is a statement about what timing cannot exclude; it does not say that the networks have such offsets.
- Documented reporting delays cited next to it in the text (not measurements on these logs): IEEE 802.1Q fngAlarmTime default 2.5 s; ITU-T G.7710 fault cause persistency function and 15-minute registers with thresholds (table of contents of the 10/2020 edition); US Patent 6,009,530 (clock setting by management messages accurate to 3-5 s). No open alarm dataset with both a device time and a collector time per event was found (searches of 25 Dec 2026), so the offsets of real telecom logs remain unmeasured in this paper.
- Structure note: the appendices with results (simulated logs, third-party benchmarks, injected offsets, polling grid, certificate, robustness, status table) were moved to a Supplementary Materials file (Sections S1-S7); Appendices A-C (OTH model, designs, bounded reversal) stay in the article. No number was changed by the move.

### Correction to the G38 pre-registration and to the reading of P19 (recorded 2026-12-25 17:35, after an external audit)
- The G38 entry says "the middle level is the level of G8". This is true for bursty immigrants (sigma 1.5), the delay kernel (sigma 1.5) and re-raised alarms (m = 3), but not for timestamp resolution: G8 used 1 s, which is the first of the three levels (1, 10, 60 s), not the middle one. The error is in the entry and was not noticed before the runs.
- P19 was worded "at the middle level". The outcome entry evaluated resolution at the level of G8 (1 s: 0.925, 0.927) and reported P19 as held. Read literally, at the middle level (10 s), resolution gives 0.720 and 0.686, below 0.80, so P19 as worded fails for resolution and holds for bursty, kernel and repeats. Both readings are now reported: the level of G8 reproduces G8 for all four artefacts; the prediction as worded held for three of four.
- P20 (failed for resolution) and P21 (held; lowest cell 0.618) are unaffected. No number changes.

## Amendment to G37: OTH at the edge count of THP for each seed (G37b; written 2026-12-25 17:35, before these fits)
- Reason (R2.4, external audit): G37 scored OTH at k = 38 for every seed, while converged THP returned 35 to 44 edges (10 s) and 35 to 42 edges (30 s); the sizes are equal in 7 and 6 of 20 logs. A comparison at equal size needs k = the edge count of THP for the same seed.
- Design: the forty logs of G36/G37 (18V training period, random integer offsets within 10 and 30 s, seeds 400-419). OTH with offsets is refitted on each log (the score matrices of G37 were not stored) and scored at k = 38 (must reproduce G37) and at k = THP edge count of that seed (from `G36_results.csv`). Script `work/G37B_EQUAL_SIZE.py`; table `work/G37B_results.csv`.
- Predictions. P18b: at equal size the paired difference OTH minus THP is negative with a 95 % bootstrap interval (10,000 draws) below zero at 10 s, and its interval lies below +0.05 at 30 s. Check: the F1 at k = 38 equals the G37 value for every seed.

### G37b outcome (recorded 2026-12-25 17:45)
- 40 fits, about 10 s each; table `work/G37B_results.csv`. Check passed: F1 at k = 38 equals the G37 value for all 40 logs (largest difference 0.0).
- THP edge counts: 35 to 44 at 10 s (38 in 7 of 20 logs), 35 to 42 at 30 s (38 in 6 of 20).
- OTH at the edge count of THP: 0.348 at both sizes. Paired difference OTH minus THP at equal size (bootstrap seed of `NUMBER_AUDIT.py`): -0.094 [-0.123, -0.064] at 10 s; -0.032 [-0.064, 0.000] at 30 s. OTH above THP in 1 of 20 and 5 of 20 logs.
- P18b holds as worded (interval below zero at 10 s; below +0.05 at 30 s). At 30 s the interval reaches zero (a second bootstrap seed gave an upper end of +0.001), so the sentence of the first G37 text, "OTH stays below THP at both sizes", is replaced by: below THP at 10 s, not clearly below at 30 s.

## Exploratory analysis X40: why is F1 lower at 10 s than at 60 s resolution? (written 2026-12-25 18:04, before any run; exploratory, not a test)
- G38 left an unexplained result: timestamps floored to 10 s give a lower F1 than those floored to 60 s. X40 looks for the mechanism on seeds that G38 did not use (600-602), so that a confirmatory test can then be pre-registered on further new seeds.
- Grid: 24V and 25V; resolution 1, 5, 10, 20, 30, 60, 120 s; generator offsets U[-B̂, B̂] or zero; OTH fitted with and without its offset term. 7 x 2 x 2 x 3 seeds x 2 networks = 168 fits. Script `work/X40_RESOLUTION.py`, table `work/X40_results.csv`.
- Candidate explanations to look at: (a) the offset term of OTH interacts with the grid (then the dip disappears without the offset term or without generator offsets); (b) a kernel effect that is independent of offsets (then the dip is there in all four arms). Nothing from X40 is reported as a confirmed result.

### X40 interim reading (recorded 2026-12-25 18:11; 159 of 168 exploratory fits, three processes still running)
- OTH without its offset term loses F1 steadily as timestamps get coarser, with or without generator offsets (25V, generator offsets on: 0.863, 0.860, 0.860, 0.851, 0.833, 0.791, 0.696 at 1, 5, 10, 20, 30, 60, 120 s).
- OTH with the offset term has the dip (25V: 0.948, 0.734, 0.705, 0.691, 0.727, 0.786, 0.705) and meets the fit without offsets from 60 s on (0.786 against 0.791; 24V 0.805 against 0.815). The dip is also there when the generator has no offsets (25V: 0.953, 0.811, 0.755, ...), so it comes from the offset term fitted on a grid of 5 to 30 s, not from the offsets of the data. Candidate (a) of the X40 entry.
- These are exploratory numbers on three seeds and are not reported as results.

## Pre-registration G40: the offset term explains the non-monotone effect of timestamp resolution (written 2026-12-25 18:11, before any G40 fit; hypothesis taken from X40)
- Design: generator of G38 with offsets U[-B̂, B̂], 24V and 25V, new seeds 610-619, timestamps floored to 1, 10 and 60 s, OTH fitted with and without its offset term on the same logs. 2 x 10 x 3 x 2 = 120 fits. Script `work/X40_RESOLUTION.py --gen 1 --res 1,10,60`; table `work/G40_results.csv`.
- Predictions (each for both networks).
  - P22: without the offset term the mean F1 does not rise by more than 0.02 from 1 to 10 s or from 10 to 60 s.
  - P23: at 10 s the fit with the offset term is below the fit without it; the paired difference (with minus without) is at most -0.05 and its 95 % bootstrap interval over seeds (10,000 draws) lies below zero.
  - P24: at 60 s the two fits agree: the absolute mean paired difference is below 0.03.
- Reading rule: if all three hold, the failure of P20 in G38 is attributed to the offset term on coarse timestamps; the real logs have one-second timestamps, where the offset term does not lower F1 in G38 (0.925, 0.927 against base 0.945, 0.923). If any fails, it is reported as failed.

### X40 final table and G40 outcome (recorded 2026-12-25 18:16)
- X40 finished (168 fits, `work/X40_results.csv`); the interim reading stands. Exploratory.
- G40: 120 fits on the server (started 18:11, after the entry), table `work/G40_results.csv`. Mean F1 [95 % bootstrap interval], without / with the offset term, and paired difference (with minus without):
  - 24V: 1 s 0.907 / 0.950, +0.042 [0.032, 0.053]; 10 s 0.903 / 0.709, -0.194 [-0.204, -0.182]; 60 s 0.820 / 0.817, -0.004 [-0.016, 0.005].
  - 25V: 1 s 0.891 / 0.920, +0.028 [0.003, 0.053]; 10 s 0.890 / 0.724, -0.166 [-0.195, -0.136]; 60 s 0.794 / 0.789, -0.005 [-0.017, 0.005].
- P22 holds (without the offset term: 0.907, 0.903, 0.820 and 0.891, 0.890, 0.794; no rise). P23 holds (-0.194 and -0.166, intervals below zero). P24 holds (0.004 and 0.005, below 0.03).
- Reading: the non-monotone effect of resolution in G38 is produced by the offset term of OTH when timestamps are floored to a grid of about the size of the offsets (5 to 30 s in X40). On such a grid the offset term lowers F1; at 60 s and coarser it has no effect; at one second it raises F1 by 0.03 to 0.04. The real logs have one-second timestamps. The failure of P20 in G38 stays recorded as a failure; G40 supplies the tested explanation.

### Note on `X40_RESOLUTION.py` (recorded 2026-12-25 19:03, after an external audit)
- The script inherited the default output name `G38_results.csv` from the G38 script. It was always run with an explicit `--out`, so no result file was overwritten (the checksum of `G38_results.csv` is unchanged). The default is now `X40_results_new.csv`, the default seeds are those of X40, and the script stops if the output file exists. No result changes.
