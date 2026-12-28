# Precision-oriented EDAR: frozen replay replication and matched operating-point protocol

**Status:** analysis plan fixed before running fusion on seeds 9102 and 9103. Seed 9101 was examined first; it is the developmental pilot, not a confirmation set. This is a continuation of V13-P0 rather than a new detector. Primary model choice is informed by pilot results and explicitly identified as such.

## Objective

Characterize false-alert and evidence-precision improvements at a controlled mapped-stage recall cost under delayed and incomplete telemetry. Do not hide the previously failed 80% recall objective or relabel it as achieved. The original max-fusion primary remains part of all tables; the anchor-preferred variant (originally secondary) is selected for this follow-up before new replay results. No post-pilot change to scorer, tail correction, feature engineering, class weights, training split, alert geometry, or original four budget selectors.

## Cohorts

- Seed 9101: 24 previously completed folds, imported read-only and revalidated against frozen V11 reference rows and individual stage outcomes; no fitting.
- Seeds 9102 and 9103: 48 additional folds, each with the same eight held-out scenario splits and three telemetry disruptions. The same attack stages repeat across conditions/seeds; those are not new attacks or independent scenario clusters.
- Report replay replication (9102+9103) first, each seed separately, pilot, and pooled 72-fold results. 1440 original model/budget rows, 288 historical metric checks, 1980 historical stage checks. Up to 240 new secondary comparison rows (5 × 48), depending on validation feasibility.
- All inputs, replay, train/validation/test split, fitted class weighting, XGBoost pins and model definitions remain unchanged. Refuse source, identity, package, baseline parity, or checkpoint inconsistencies. No model or threshold is selected from held-out data.

## Frozen primary and secondary contrasts

1. **Primary follow-up:** anchor-preferred fusion at nominal validation budget 1.0 versus V11 semantic baseline at 1.0. Estimate absolute recall delta, evidence-precision delta, pooled FA/h delta, relative FA reduction, individual stage loss/rescue, and paired latency. Precision and rate improvements must be described relative to the recall cost. No arbitrary noninferiority margin or claim of significance from point estimates.
2. **Fixed practical comparison:** same fusion at budget 1.0 versus V11 0.1. Selected using pilot only; on new seeds report actual recall, precision and FA/h gaps even if no longer matched.
3. All original five model families/policies at all four budgets: 0.1, 0.387, 0.5, 1.0. Descriptive observed three-objective Pareto frontier (recall/precision maximize, FA/h minimize); do not select a new primary from the held-out frontier.

## Additional validation-only operating-point matching (new seeds only)

Use the fusion anchor-preferred budget-1.0 geometry and cooldown, identical V11 semantic scorer. Re-evaluate a union of the existing candidate-threshold sets from the four budgets, the compatible V11 thresholds and fusion threshold. Every candidate's actual validation alerts are measured after release/cooldown. Require worst validation FA/h <= 1.0, pooled evidence precision >= 0.85 if there are alerts. A zero-alert point is feasible for rate constraints with undefined precision, but not a precision match.

- Recall match: V11 validation mapped-stage recall >= fusion validation recall; choose smallest pooled validation FA/h (tie: higher precision, higher recall, higher threshold).
- FA-rate match: V11 pooled validation FA/h <= fusion validation rate; maximize validation pooled recall, then lower FA/h, higher precision, higher threshold.
- Precision match: V11 validation evidence precision >= fusion validation precision; maximize validation pooled recall, then lower FA/h, higher precision, higher threshold. A zero-alert V11 candidate is ineligible.
- Infeasible matches stay explicitly infeasible; report validation feasibility denominator. Hold-out comparison uses only folds eligible on validation. Report achieved test differences, not assert equality. No threshold optimization on held-out data.
- Separately compare the **same** fused score and fixed geometry under existing V9 fixed-wait and bounded-reassessment mode (1 and 2) versus immediate release at validation budget 1.0. Threshold candidates and selection objective are the original validation policy, not tuned using test outcomes. These are policy ablations, not claims that the new scoring method itself implements new reassessment. No new XGBoost fits for these comparisons.

## Statistical reporting

Use paired resampling of the eight held-out scenario clusters, keeping all seeds/conditions for a cluster together, 10,000 draws and fixed RNG. Report percentile intervals for paired recall, precision and FA/h deltas and relative FA reduction; report precision and ratio draws with defined denominators. Also report original stage IDs paired by condition/scenario/seed. Include rescue, loss, net counts and low-volume slices. Paired latency is computed only for observations detected by both methods. Precision is evidence precision (emitted evidence-window measure, not unique attack-stage precision); recall uses mapped stages, with all-stage recall reported separately. Nominal validation FA caps are not test guarantees: report violation counts, worst test FA/h, pooled rate and strict false-alert rate. No multiple-testing correction is claimed: the additional match and release comparisons are secondary/exploratory. Eight scenario clusters are limited; even if intervals exclude zero this is not external independent confirmation.

## Paper framing

Precision-oriented cyberattack detection under delayed/incomplete telemetry. Highlight the observed precision/alert burden trade-off, baseline comparison at stricter operating point, negative result on recall, and failure decomposition. Prior 80% target remained unmet; sparse-evidence specialist training and hard-negative learning are future work unless separately executed. Do not claim operational analyst workload or real-world generalization measured by this offline benchmark. An independent dataset or previously unseen scenarios would still add external validity.

## Runtime and outputs

48 new fits groups (three exact models per new fold), no refit for the 24 completed pilot folds. Local staged inputs and raw feature cache, content-addressed score caches; preserve Drive checkpoints at every fold boundary. Expected roughly two to three hours or more, depending on Colab compute; no runtime guarantee. Use separate output identity from V13-P0. No automatic further seeds or new specialists. Final CSVs include model/seed/condition operating points, cluster intervals, matched and release results/eligibility, stage slices, descriptive Pareto frontier, historical parity, full row/stage detail, source checkpoint hashes, and plots. Partial replication is always labeled not complete, not accepted as the full three-seed experiment.
