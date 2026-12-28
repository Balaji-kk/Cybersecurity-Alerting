# Intervention experiment results

## Completed diagnostic work

The three normalized input hashes, all eight raw-feature hashes and frozen code hashes were verified against the original experiment identity. All 330 historical stage-level availability, window feasibility and arrived-count records matched exactly. Both new seeds (9104, 9105), three regimes and eight scenarios were used for 48 new diagnostic folds (330 stage observations per geometry).

For width 900 s, hop 60 s and deadline 900 s, halving delay reduced unavailable observations from 51 to 29 and increased the relaxed feasibility ceiling from 277/330 (83.94%) to 300/330 (90.91%). Halving hop recovered 2 additional feasible observations (279/330, 84.55%) and did not affect availability. At W=300 s, H=30 s, the ceiling changed from 279/330 to 300/330 under half-delay and was unchanged under half-hop. These are relaxed bounds, not achieved detector recall.

## Completed scored evaluation

Completed 48/48 folds, 330/330 mapped stage observations. Each arm is evaluated on the same held-out observations across the two new disruption seeds and three conditions.

| Intervention | Detected / mapped | Recall | Evidence precision | Conservative FA/h | Rescued | Lost | Availability misses | Window misses | Below threshold | Policy misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 229/330 | 69.39% | 94.48% | 0.03112 | 0 | 0 | 51 | 0 | 48 | 2 |
| half_delay | 236/330 | 71.52% | 91.18% | 0.03390 | 16 | 9 | 29 | 1 | 61 | 3 |
| half_hop | 229/330 | 69.39% | 94.35% | 0.03164 | 1 | 1 | 51 | 0 | 48 | 2 |
| higher_budget | 233/330 | 70.61% | 89.95% | 0.06189 | 4 | 0 | 51 | 0 | 44 | 2 |
| validation_guided | 235/330 | 71.21% | 91.53% | 0.03599 | 14 | 8 | 38 | 1 | 54 | 2 |

### Intervention findings

- **H1 (delay):** availability misses fell from 51 to 29; 16 stage observations were rescued and nine lost, a net gain of seven. The below-threshold count rose from 48 to 61, showing that earlier evidence availability does not guarantee scoring recovery.
- **H2 (hop):** availability stayed unchanged at 51 misses; both baseline and half-hop had zero window misses at the selected geometries. One new detection and one lost detection produced no net recall gain. The fixed-geometry relaxed ceiling differs from the achieved detection result.
- **H3 (budget):** below-threshold misses fell from 48 to 44, with four net additional detections. Conservative false releases rose from 179 to 356.
- **Validation-guided:** 14 rescues and eight losses gave six net additional detections compared with baseline. Compared with the higher-budget arm, it detected two more observations with 41.85% lower pooled conservative FA/h. It did not beat half-delay in recall or false-alert rate; it had slightly higher evidence precision. The comparison is not cost-matched.

Validation-guided selection is based on the largest baseline failure category on validation scenarios only; it can choose different nominal budgets. All false-alert rates and precision are conservative evidence-label endpoints, not verified incident-level performance. The paired changes and condition-level summaries are in results/. The 0.1 nominal baseline validation budget is not a test guarantee; observed budget violations are recorded in scored_summary.csv.

The full scored experiment was aggregated from 48 saved checkpoints and stage-level eligibility was matched to the independent diagnostic computation. This verifies stored outcomes and consistency, not an independent external execution.

## Historical budget analysis

Original 48 replication folds, semantic anchor: 220/330 detections at each of B=0.1, 0.387, 0.5 and 1.0. Fusion: 221/330 at each. The conservative false-alert counts and precision worsen as budget increases. The geometry or cooldown changes in eight folds between B=0.1 and 1.0; this historical sweep is not an isolated threshold intervention. New scored higher_budget arm holds geometry, cooldown, and scores fixed.

## Interpretation and limits

The diagnostic interventions verify quantitative feasibility effects, not independent causal generalization or a guarantee of detection gains. Availability and tick nesting imply monotonic feasibility under these interventions; the empirical magnitudes and burden of actual scored recovery are the substantive results. All eight scenarios were used in development; new seeds vary simulated disruptions but do not add independent scenarios. No confirmatory p-values are asserted. Report only complete results as a completed benchmark.
