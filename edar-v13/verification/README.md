# EADD: Verification and reproducibility artifacts

Associated manuscript: **Evidence Availability–Detection Decomposition for Delayed Cyber Alerting: An EDAR Case Study**. Author: Balaji Kothandaraman (ORCID 0009-0002-0073-5042).

This verification package provides the frozen implementation, original configuration, derived results and seed-9101 checkpoints. It supports independent source inspection and result verification without new experiments. The exact third-party raw wrapper and normalized Parquets are excluded pending redistribution permission; they must be obtained from the author for a byte-identical rerun. No DOI or independent full replay is claimed.

## Verify existing outcomes without new experiments

Extract the package, then run:

```bash
python verify_archive.py
python verify_timing_archive.py
python verify_attribution.py
python verify_endpoint.py
```

The checks validate manifest and original code digests, 72 completed fold keys (24 developmental; 48 frozen replay-replication), 1,440 core result rows, 9,900 stage observations distributed across scorer/budget combinations, historical-control parity, policy-specific miss counts and all 24 original pilot-checkpoint digests. The first three scripts use only Python's standard library; the endpoint check requires pandas. With the exact normalized inputs and pyarrow installed, run `python verify_endpoint.py --normalized /path/to/normalized` to independently recompute the original scenario durations, checking all three input digests. To reconstruct paper exhibits from archived outcomes, install pandas, numpy and matplotlib in a separate environment and run `python reconstruct_exhibits.py`. The resulting tables/figures are descriptive post-processing, not new models, replays, or experiments.

To verify the raw duplicate count directly, obtain the original AIT-ADS archive (`ait_ads.zip`) at https://doi.org/10.5281/zenodo.8263181, or use the private exact raw wrapper, and run:

```bash
python audit_raw_dedup.py /path/to/ait_ads.zip --out raw_dedup_recheck.csv
```

The script checks the 2,655,821 original records, 585 repeated AMiner lines and 2,655,236 remaining records. It does not regenerate normalized inputs or mappings. Its already-verified output is `reconstructed/raw_dedup_audit.csv`.

## Contents

- `frozen_code/`: original frozen implementation, dependencies, parity references and protocols, unmodified.
- `sources/`: original fold/stage outputs, comparisons, confidence intervals, provenance, parity, experiment identity and software environment.
- `pilot/`: all 24 original pilot JSON checkpoints and their 48 parity CSVs and three configuration JSONs.
- `reconstructed/`: results tables, empirical slices and figures, plus the raw-count audit.
- `reviewer_method_audit.md`: detailed method specification and correspondence to frozen functions.
- `full_rerun_instructions.md`: original-input and execution requirements; paths refer to the separate exact-input package.
- `SHA256SUMS.json`: package integrity manifest.

The frozen protocol used eight scenarios; all informed development. Seed 9101 is developmental; 9102 and 9103 replicate disruptions on the same corpus. Replication does not establish new-scenario generalization. No model was refit or replayed to prepare this archive. The aggregate trial outputs alone do not independently verify all underlying causal timing or score generation.

## Public data origin and exact input limitations

AIT Alert Data Set, M. Landauer, F. Skopik, and M. Wurzenberger; Zenodo version 1 (2023), https://doi.org/10.5281/zenodo.8263181. AIT-ADS paper: https://doi.org/10.1145/3675741.3675748. Dataset creators' repository: https://github.com/ait-aecid/alert-data-set.

Exact SHA-256 digests for the normalized Parquet inputs and raw wrapper are in `sources/experiment_identity.json`. For exact end-to-end regeneration, obtain the normalized inputs and complete wrapper from the author, subject to redistribution rights; then follow `full_rerun_instructions.md`. Model fitting and raw joins are not reproduced merely by running the verification scripts. Original checkpoints from the 48 later folds are not in this archive; their original archived result records and provenance are included.

The prior author manuscript underlying Table I was supplied privately as `prior_study/Freshness_Alert_Cyber.pdf` in the existing reviewer supplement, SHA-256 `b200c6517f4194dc31e73a1bd01f2cbaec372825220a0df0ee427f5e84a66300`. It is not re-distributed here. The prepublication study is Confluence 2027 paper 2079, “Freshness-Aware Alert-Release Decisions for Multi-Stage Cyberattack Detection Under Delayed and Incomplete Telemetry: A Comparative Study.” The prior evidence envelope appears on p. 8, Fig. 5.

## Endpoint audit

The independent endpoint audit used all three hash-matched normalized Parquets and the one-to-one alert/label join. It verified 8 scenario durations, 1,440 core and 238 matched fold rows, 480 original pilot checkpoint rows, and 480 aggregate operating-point rows. See `endpoint_verification.json`, `scenario_exposure.csv`, `verify_endpoint.py`, and `endpoint_method.md`. The audit did not regenerate release indices, evidence assignments, or scores; archived false-release counts were used.

