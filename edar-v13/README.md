# EADD / EDAR V13 verification artifacts

Companion to *Evidence Availability–Detection Decomposition for Delayed Cyber Alerting: An EDAR Case Study*.

## Public frozen archive

[Download the complete verification archive](verification/ISDFS_2027_EADD_Verification_Archive.zip) (SHA-256 `b8e53b5c4ed5f23b089fa88ebe7f98dda0f2984ec35e8642a98a78a7e696b0e5`). Extract it into an empty directory. It contains all 28 frozen implementation/protocol/reference files, exact configuration and package pins, 24 original pilot checkpoints, 72-fold core results, matched results, stage-level outcomes, historical parity, reconstructed exhibits, data-preparation/execution instructions and verification scripts. No raw telemetry, exact normalized Parquet data or raw wrapper is included; obtain those exact inputs from the author subject to redistribution permission. The public AIT-ADS dataset is available at https://doi.org/10.5281/zenodo.8263181. The raw-count audit does not recreate the full normalization/mapping pipeline.

## Verify without rerunning experiments

```bash
python verify_archive.py
python verify_timing_archive.py
python verify_attribution.py
python -m pip install pandas
python verify_endpoint.py
```

The endpoint checker independently verifies archived fold and pooled rates against the published scenario exposure table. With exact inputs and pyarrow, `python verify_endpoint.py --normalized /path/to/normalized` additionally checks all three frozen input hashes and recomputes exposure from the joined original timestamps.

- [Endpoint verification report](verification/endpoint_verification.json)
- [Endpoint source audit and limits](verification/endpoint_method.md)
- [Scenario exposure table](verification/scenario_exposure.csv)
- [Exact-rerun requirements and execution commands](verification/full_rerun_instructions.md)
- [Archive README](verification/README.md)
- [Endpoint verification script](verification/verify_endpoint.py)
- Frozen source, checkpoint configs, original results and verification scripts are all contained in the ZIP.

Independent verification from hash-matched inputs confirmed all eight exposure durations, 1,440 core and 238 matched row endpoints, 480 pilot checkpoint rows and 480 aggregate operating points. Replication at B=1.0: 454/5752.105 = 0.07893 FA/h (anchor), 588/5752.105 = 0.10222 FA/h (fusion). Counts are archived, not independently regenerated from release traces. No new model fit, disruption replay or independent full rerun was performed. New replay seeds reuse the same eight scenarios, so they do not show generalization to independent scenario populations. Earlier protocols and logs in this directory remain unchanged.
