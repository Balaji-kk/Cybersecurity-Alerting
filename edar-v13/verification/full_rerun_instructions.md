# EADD / EDAR exact rerun inputs

Use the public verification ZIP and the separate exact-input companion supplied by the author. No model was trained, replay executed, threshold selected, or new experiment conducted in preparing this input bundle. Files recovered from the author's archived experiment and Drive were checked against the frozen experiment identity.

## Contents

- `normalized/`: the original three Parquet tables. All three SHA-256 values equal the original `experiment_identity.json` values.
- `ait_ads_dataset.zip`: exact raw wrapper used by the original extractor; SHA-256 equals the frozen experiment identity. It includes the public Zenodo files and authors' per-alert CSV archive; see its internal README and SHA256SUMS for attribution and source identifiers.
- `pilot/{independent,correlated,outage}/`: 24 original seed-9101 fold checkpoint JSONs, 48 original parity CSVs and three original condition configuration JSONs. All 24 checkpoint digests match `fold_provenance.csv`. Every archived parity CSV row reports all_match=true. The three config files identify the expected normalized inputs, software versions, raw archive, and raw feature hashes.
- `experiment_identity.json`, `fold_provenance.csv`: verbatim frozen records copied from the original result archive.
- `verify_inputs.py`, `SHA256SUMS.json`: artifact integrity verification; no model imports.

The exact-input companion remains a private author/reviewer bundle, not part of the public verification package. The underlying AIT-ADS data is credited to M. Landauer, F. Skopik, and M. Wurzenberger, Zenodo, doi:10.5281/zenodo.8263181; paper doi:10.1145/3675741.3675748. Consult the dataset and author repository terms before redistribution, and retain the attribution/README inside the raw wrapper. No proprietary live operational logs are claimed to be evaluated.

## Verify without training (recommended for reviewers)

Obtain and extract the separate original exact-input companion from the author, then run its `python verify_inputs.py`. It validates all bundled file bytes plus original experiment-identity and checkpoint hashes. Separately extract this public verification ZIP and run `python verify_archive.py`, `python verify_timing_archive.py`, and (with pandas, numpy and matplotlib installed) `python reconstruct_exhibits.py`. Those scripts verify archived results and rebuild paper exhibits, without simulating or fitting anything.

## Optional full replay, not required to reproduce the reported exhibits

Create a new output directory; do not reuse or modify historical checkpoints. Follow the pinned package versions and Python environment in the reviewer supplement, particularly `frozen_code/requirements.txt` and `sources/environment.txt`. From the frozen_code directory, point to the extracted input bundle with INPUT (absolute path) and an empty WORK directory (absolute path). Use appropriate shell variable quoting.

```bash
python prepare_raw_v11.py --normalized "$INPUT/normalized" --archive "$INPUT/ait_ads_dataset.zip" --out "$WORK/raw_features"
```

Check the resulting manifest against the pilot config's raw_manifest, including all eight feature-file checksums. If any digest differs, stop and investigate the environment rather than claiming an exact rerun.

The original pilot JSONs are supplied so the confirmation script does not have to refit seed 9101. For each new seed (9102 and 9103) and condition (independent, correlated, outage), run the same frozen command in a fresh work/archive directory. For example:

```bash
python run_confirm.py --normalized "$INPUT/normalized" --raw-features "$WORK/raw_features" --out "$WORK/local/9102/independent" --archive "$WORK/confirm/9102/independent" --cache "$WORK/cache" --condition independent --seed 9102
```

After the six seed-condition slices complete, aggregate using the exact original pilot:

```bash
python aggregate_confirm.py --root "$WORK/confirm" --pilot "$INPUT/pilot"
```

A full rerun still requires reconstructing raw joins, pinned dependencies, training/replay compute and a compatible environment. The 48 replication checkpoints are not distributed as raw JSON in this input package: the supplement contains their original archived stage/fold outcomes and provenance. We have verified inputs and pilot identity, not independently demonstrated an end-to-end rerun after this packaging operation.

## Dataset preparation boundary

1. Download AIT-ADS version 1 from the dataset DOI; consult the original dataset repository and the published labeling/mapping rules.
2. Run `python audit_raw_dedup.py /path/to/ait_ads.zip --out raw_dedup_recheck.csv` (from the public archive root). Deduplication retains the first raw-line SHA-1 digest per scenario, in source order; 585 AMiner duplicates are removed.
3. The exact normalized tables (alerts, labels, stages) and the original raw wrapper must pass the digests in `sources/experiment_identity.json`. The public raw-count audit is not a full normalization/mapping generator. Obtain the archived exact-input companion from the author, subject to redistribution permission, rather than substituting an unverified reconstruction.
4. The frozen `prepare_raw_v11.py` command above regenerates the raw-feature join from these verified inputs; confirm the per-scenario feature hashes in the supplied pilot configs before running the frozen confirmation command.
