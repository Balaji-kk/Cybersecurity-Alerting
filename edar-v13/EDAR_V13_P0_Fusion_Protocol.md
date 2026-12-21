# EDAR V13 P0 — Validation-calibrated complementary model fusion

**Status:** proposed, frozen before the next pilot; not yet executed.  
**Purpose:** isolate complementary scoring from sparse-specialist retraining, hard-negative training and alert reassessment.  
**Version:** V13-P0 specification, 20 December 2026.

## 1. Data and split

Use the exact hash-verified AIT-ADS normalized and raw-feature inputs, package versions and replay conditions from V12.1 FAST. Sort the eight scenario names, hold out one as test, use the following three cyclically as validation, and use the other four for fitting. Repeat for every held-out scenario. For example, fox is held out; harrison, russellmitchell and santos are validation; shaw, wardbeck, wheeler and wilson are fitting. No event-level random split. Freeze seed 9101 and the independent, correlated and outage conditions: 24 folds, 165 mapped-stage observations (55 distinct stages across three conditions). Preserve the original arrival ordering, delay/loss replay, 900-second detection deadline, training sampling, weighting, feature allowlist, and causal rolling windows.

The three validation scenarios are used for both negative-tail calibration and threshold selection, exactly as in V11. This is intentional to match the historical control; validation performance is not an independent performance estimate. The formulas below are fixed, not hyperparameter-searched. The held-out scenario is not used for training, reference distributions, threshold selection, window geometry choice or candidate selection. If later tuning weights is necessary, do so in a separately registered inner scenario-level experiment, rather than expanding this pilot's model search. Prior V11/V12.1 held-out diagnostics informed the design: even with leakage-free per-fold prediction, results on this same benchmark remain exploratory and not independent confirmation.

## 2. Model inputs

- A: `raw_semantic_stage_balanced` — exact V11 anchor.
- B: `raw_structured_stage_balanced` — existing structured stage-balanced model.
- C: `sparse_stage_balanced` — existing normalized sparse-feature stage-balanced model.

Do not train the new V13 signature/context, sparse or hard-negative specialists in P0-1. The earlier six-model event diagnostic identified seven of the 18 original failures as having their best validation-negative event tail under C, two under B, one under `sparse_unbalanced`, and eight under A. The proposed three-family experiment therefore covers nine of the ten observed alternative-model best ranks; those event ranks are not equivalent to recovered stage detections. Exclude `sparse_unbalanced` at this first stage rather than introduce an additional fit/search. The per-stage rank diagnostic CSV is a retrospective interpretation artifact, NOT a model input or routing table. No stage type, stage ID, scenario/test identity, known-positive count or labels enter deployment scores. No new score may depend on later-arriving telemetry.

## 3. Window calibration

For each model m, each geometry g in `{(300,30),(900,60)}` (width, hop, seconds), and each causal host window w, use the same rolling maximum as V11:

`M_m(w) = max(event_score_m(e) for arrived events e in w)`.

Using validation scenarios v and only fresh windows containing no known-positive event (unknown remains in the conservative nonpositive pool), build sorted arrays `N[m,g,v]`. On a score x, define a scenario-balanced smoothed upper tail including ties:

`T_m(x) = mean_v((1 + count(N[m,g,v] >= x))/(1 + len(N[m,g,v])))`.

`R_m(w) = -log10(T_m(M_m(w)))`.

Use exactly `run_v10.tail_fraction` semantics; reject empty aggregate reference pools, preserve ties, and never normalize a test distribution with its own labels. A raw probability is not calibrated as a true attack probability; the transformed value is a negative-tail rarity score.

## 4. Fixed policies (five per fold and budget)

1. **anchor** `raw_semantic_stage_balanced`: original V11 rank and original immediate-release selector; independently reproduce the historical control first.
2. **structured_only_matched**: `R_B`.
3. **sparse_only_matched**: `R_C`.
4. **p0_max_fusion** (primary): `U(w) = max(R_A(w), R_B(w), R_C(w))`.
5. **p0_anchor_preferred_fusion** (predeclared secondary ablation): `U(w) = max(R_A(w), R_B(w) - log10(2), R_C(w) - log10(2))`. Alternatives need a twofold rarer empirical negative tail to outrank A before final recalibration. No optimized weight search.

For each fusion rule separately, build validation fresh-window nonpositive reference arrays of U, then compute `F(w) = -log10(mean_v((1 + count(U_negative_v >= U(w)))/(1 + len(U_negative_v))))`. This joint empirical calibration corrects the tendency of maxima over multiple scores to increase under the nonpositive class. It is not a guarantee of test false-alert control under distribution shift. No event-level score maxima from different time windows may be combined. All models use identical host/window boundaries.

Keep immediate release only (`run_v9.evaluate`, mode=0); freeze the same width/hop/cooldown selected by V11 for the relevant fold/budget for all four non-anchor methods. There is no fixed waiting, H1/H2/H3 adjustment, rescue rule, specialist routing or adaptive reassessment in this experiment. High-volume stage regression is an evaluation outcome, not a routing rule in P0-1.

## 5. Threshold selection

Use original candidate generator `run_v9.candidates` for each method, augmented with the V11 anchor threshold; no dense parameter search. Budgets: 0.1, 0.387, 0.5, 1.0 FA/h; the primary and strict endpoints are 1.0 and 0.1. At each threshold, apply the actual immediate release and cooldown on each validation scenario. Feasibility: worst validation scenario FA/h <= the nominal budget and validation pooled evidence precision >= 0.85 (existing V11 floor). Treat no-alert configurations as feasible but report undefined test precision when emitted=0. Objective: maximize mean validation scenario mapped-stage recall minus 0.25 times its population standard deviation. Use V11 tie-breaks: pooled recall, lower pooled FA/h, higher pooled precision, higher threshold. Geometry/cooldown are already matched and not retuned. The anchor uses the exact original selector and thresholds. Log the threshold candidate set and chosen configuration; freeze all parameters before held-out evaluation. Do not tune thresholds against the target 18 held-out failures or the realized historical test FA/h.

## 6. Runtime implementation

- Use local `/content` staged Parquet inputs and raw-feature cache with SHA-256 verification; leave Drive as durable result storage. New result identity must include input, source code, model definitions, replay, package versions and policy configuration hashes. Never overwrite V11 or FAST outputs.
- FAST `anchor_fast.py` and `fold_fast.prepare` fit/cache only model A; B and C must be fitted if their exact predictions are not already cached. Old result ZIP/aggregate diagnostics do not contain the aligned scores needed to fuse. If the original local cache survives and identity checks pass, reuse model A scores and geometry. Otherwise reconstruct A exactly as before. Never load arbitrary user-provided pickle caches; only trusted local cache with verified identity, checksums, and alignment.
- Reuse identical negative samples, cross-scenario rarity calculations, normalization and training design; retain all confirmed positives, exclude unknown training labels as in V11. For new B/C fits share feature construction and fit only the stage-balanced members of the existing model families. Do not change XGBoost training parameters/weights or use warm starts that change the historical scoring model.
- Cache aligned per-event scores keyed by full fold identity, model ID and scenario. Reuse window geometry and sorted negative reference arrays within all sweeps. Check lengths/order/arrival and feature identity; store numeric arrays and integrity manifests, not raw payload dumps. Check anchor threshold/geometry and stage-level parity before accepting a fold. Archive compact fold results, configuration, timings and parity after each completed fold; keep checkpoints restartable. A local score-cache hit skips inference/fitting only for models present with exact identity; no guaranteed hit or runtime before testing. Keep existing 2 CPU threads per learner and FAST thread caps; no concurrent folds unless RAM permits.
- First smoke fox / independent / seed 9101, then remaining pilot folds. Smoke is not a tuning set; it only checks execution and parity. Five policies x four budgets x 24 folds = 480 result rows (20 per fold). Aggregate only after all 24 folds have completed. No automatic 72-fold continuation or specialists.

## 7. Outcomes and gate

At budget 1.0, historical V11 pilot has 122/165 detected (73.94%), 75.43% evidence precision and pooled 0.1537 FA/h. At budget 0.1, V11 has 117/165 detected (70.91%), 92.64% evidence precision and pooled 0.0455 FA/h. Compare unrounded fold-derived pooled values. For each policy and test budget, report:

- pooled mapped-stage recall, evidence precision, pooled FA/h, maximum and per-scenario FA/h, strict FA/h, alert count, five-minute recall, latency among detected stages, and paired latency on stages detected by both methods;
- availability/window ceiling, threshold and decision/suppression misses; same geometry must match availability;
- paired `rescued = !anchor_detected & candidate_detected`, `lost = anchor_detected & !candidate_detected`, `net = rescued - lost`; verify net equals total hit difference on the complete joined observations. Report stage type, arrived mapped-event volume (1, 2–5, 6–25, 26–100, 101+), disruption and scenario; these ground-truth slices are post-evaluation only. At 1.0 separately count rescue among the original 18 below-threshold observations and the single decision/suppression failure. Report high- and low-volume regressions even if net increases.
- paired cluster bootstrap of recall, evidence precision and pooled FA/h deltas, resampling the eight scenario clusters with all conditions paired together, fixed bootstrap RNG, >=10,000 draws; percentile intervals; label exploratory given eight clusters and repeated benchmark development. No claim of statistically significant improvement unless supported by appropriate interval evidence.

Primary gate (budget 1.0, predeclared max-fusion): 132/165 detections (>=80%), evidence precision >= actual V11 pooled precision and pooled FA/h <= actual V11 pooled FA/h; report per-fold budget violations, latency and five-minute recall. A useful but sub-target result is a positive net gain with the same operating-point precision/rate constraints. For strict 0.1: maintain >=117/165 hits, >=actual V11 precision and <=actual V11 pooled FA/h. Report both gates separately; never substitute a less stringent budget or a different fusion ablation for the primary result after evaluation. If primary fails but an ablation improves, document that as exploratory, not a pass, and pre-register its further evaluation. If no policy improves the recall/rate frontier, proceed to separately controlled sparse-specialist training, then hard-negative training. If P0-1 improves the frontier, assess P0-2 incremental benefit against both V11 and the frozen fusion; only add bounded reassessment after scoring improvements are established.

### Required artifacts

`experiment_identity.json`, per-fold checkpoint/parity CSVs, `stage_results.csv`, `stage_details.csv`, `fusion_calibration_audit.csv`, `fusion_model_contribution.csv` (winning raw-rank family per window, descriptive only), `paired_stage_delta.csv`, `stage_delta_by_volume.csv`, `stage_delta_by_type.csv`, `stage_delta_by_condition.csv`, `paired_cluster_bootstrap.csv`, `accuracy_gate.csv`, `fast_stage_timing_summary.csv`, `historical_v11_control_parity.csv`, and result archive with exact code and reference metadata. Enforce unique key `(condition, test, seed, budget, policy, stage_id)` for matching stage rows. Strictly exclude test outcome files and per-stage diagnostic labels from scoring/training.

## 8. Interpretation limits

Eighteen V11 below-threshold observations correspond to only eight distinct scenario-stage pairs. Their improved event rank is not a guarantee of stage-level detection, and the same test slices already informed this design. The 24-fold pilot remains a developmental experiment, not external confirmation. Follow up with frozen-policy additional replay seeds, and ideally held-out scenarios or an independent dataset, to assess generalization. Achieving 80% requires 10 net additional stages relative to 122: recovering 10 of the 18 is sufficient only if no V11 detections are lost and no other stage changes. No result is asserted before execution.
