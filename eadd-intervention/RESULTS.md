# Intervention experiment results

## Completed diagnostic work

The three normalized input hashes, all eight raw-feature hashes and frozen code hashes were verified against the original experiment identity. All 330 historical stage-level availability, window feasibility and arrived-count records matched exactly. Both new seeds (9104, 9105), three regimes and eight scenarios were used for 48 new diagnostic folds (330 stage observations per geometry).

For width 900 s, hop 60 s and deadline 900 s, halving delay reduced unavailable observations from 51 to 29 and increased the relaxed feasibility ceiling from 277/330 (83.94%) to 300/330 (90.91%). Halving hop recovered 2 additional feasible observations (279/330, 84.55%) and did not affect availability. At W=300 s, H=30 s, the ceiling changed from 279/330 to 300/330 under half-delay and was unchanged under half-hop. These are relaxed bounds, not achieved detector recall.

## New scored evaluation (snapshot)

Completed 8/48 folds, 55/330 mapped observations. INCOMPLETE exploratory progress; do not report as the full experiment.

| Intervention | Detected / mapped | Evidence precision | Conservative FA/h | Rescued | Lost | Availability misses | Below threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 38/55 | 97.38% | 0.01356 | 0 | 0 | 9 | 8 |
| half_delay | 40/55 | 92.87% | 0.03129 | 3 | 1 | 6 | 9 |
| half_hop | 38/55 | 96.24% | 0.01982 | 0 | 0 | 9 | 8 |
| higher_budget | 40/55 | 81.77% | 0.13143 | 2 | 0 | 9 | 6 |
| validation_guided | 40/55 | 93.52% | 0.02921 | 3 | 1 | 7 | 8 |

Validation-guided is a pre-score selection based on the largest baseline failure category on validation scenarios only; it may select different nominal budgets, so it is exploratory, not a cost-equivalent method comparison. Full diagnostics and paired changes are in results/.

## Historical budget analysis

Original 48 replication folds, semantic anchor: 220/330 detections at each of B=0.1, 0.387, 0.5 and 1.0. Fusion: 221/330 at each. The conservative false-alert counts and precision worsen as budget increases. The geometry or cooldown changes in eight folds between B=0.1 and 1.0; this historical sweep is not an isolated threshold intervention. New scored higher_budget arm holds geometry, cooldown, and scores fixed.

## Interpretation and limits

The diagnostic interventions verify quantitative feasibility effects, not independent causal generalization or a guarantee of detection gains. Availability and tick nesting imply monotonic feasibility under these interventions; the empirical magnitudes and burden of actual scored recovery are the substantive results. All eight scenarios were used in development; new seeds vary simulated disruptions but do not add independent scenarios. No confirmatory p-values are asserted. Report only complete results as a completed benchmark.
