# EADD intervention experiment
Supplemental experiment for **Evidence Availability and Detection Decomposition: A Methodological Framework for Analyzing Delayed Cybersecurity Alerting**. This directory contains frozen source and requirements, intervention protocol, exact input/feature SHA-256 identities, completed diagnostic outputs and all 48 scored intervention checkpoints. The planned new-seed experiment is complete; the public archive permits outcome verification, not an independent full replay without the exact inputs.

## Completed experiment scope
- Historical availability/window/arrived-count record parity: 330/330 matches.
- Newly replayed diagnostic folds: 48/48 (330 mapped-stage observations per geometry). The relaxed ceilings are not attained detector recall.
- Full scored intervention: **48/48 folds**, 330/330 mapped observations (seeds 9104 and 9105, independent/correlated/outage disruptions, all eight scenarios).
- Historical budget sweep: separate from the new controlled higher-budget arm. New seeds reuse the same eight scenarios; no independent-scenario generalization or confirmatory p-values are claimed.

See [PROTOCOL.md](PROTOCOL.md), [RESULTS.md](RESULTS.md), and [scored completion status](results/scored_status.json). Checkpoints and derived stage-level intervention outcomes are provided; raw event records, normalized telemetry, raw-feature Parquets, trained models and private input bundles are not redistributed.

## Verify the public snapshot (no raw telemetry or training)
From this directory, with Python 3.12:
```sh
python -m pip install pandas==2.2.3 numpy==2.3.5
python verify_snapshot.py
```
This verifies publication-file hashes, the frozen code identities, checkpoint identities, stored diagnostic counts and the pooled scored tables by re-aggregating archived checkpoints. This is verification of archived outcomes, not an independent classifier rerun.

To reproduce the exploratory, post hoc scenario-cluster bootstrap recall-difference intervals (10,000 resamples; standard library only), run `python bootstrap_intervals.py` from this directory. The script was added after the scored outcomes were known and is not part of the locked intervention protocol.

## Exact replay and scoring (requires original inputs)
1. Obtain the exact normalized V13 inputs `alerts.parquet`, `labels.parquet` and `stages.parquet` from the author subject to dataset terms; place them in `inputs/normalized/`. Obtain or reconstruct the eight frozen feature Parquets in `raw_features/`. Their SHA-256 identities are recorded in `inputs/experiment_identity.json` and `inputs/pilot/independent/config.json`. The original AIT-ADS data are available at https://doi.org/10.5281/zenodo.8263181, with paper DOI https://doi.org/10.1145/3675741.3675748 (M. Landauer, F. Skopik, M. Wurzenberger). See the [original V13 rerun instructions](../edar-v13/verification/full_rerun_instructions.md). The public data download alone is not guaranteed to reproduce the frozen normalized files.
2. Extract the exact historical controls from the existing public verification archive:
```sh
python prepare_historical.py
```
It validates the existing archive and both extracted result tables against their original SHA-256 hashes. The archive is already in this Git repository, so there is no duplicate data deposit.
3. Install the scored-replay environment (Python 3.12 used for this experiment; all eight pinned package versions match the original experiment identity). The separate diagnostic identity records Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3; the scored environment uses the V13 pins.
```sh
python -m pip install -r frozen_code/requirements.txt
python diagnostic_intervention.py --inputs inputs --archive historical --out results
python scored_intervention.py --inputs inputs --code frozen_code --raw-features raw_features --out results/scored/9104/independent --condition independent --seed 9104
python aggregate_intervention.py --root results/scored --out results
```
Repeat the scored command for seeds 9104/9105 and regimes independent/correlated/outage. Completed fold checkpoints are skipped after identity verification. Use a new output directory if any code or configuration changes. The [Colab notebook](EADD_Intervention_Colab.ipynb) is the author-bundle workflow: it requires the separately obtained exact input ZIP, which is not published here.
 
## Interpretation
The diagnostic intervention measures relaxed evidence feasibility. H1 halves the realized pre-rounding delay and recalibrates the same frozen model. H2 halves hop and recalibrates. H3 holds scores, geometry and cooldown fixed and relaxes the nominal validation budget. Validation-guided selection uses validation failures only and can choose different nominal budgets; it is exploratory, not a cost-equivalent comparison. Actual held-out false-alert rates may violate nominal validation constraints.
