# EDAR V13 precision-oriented replay replication

Open the self-contained Colab notebook. Set PILOT_OVERRIDE if the previous complete result folder has moved. The default is the verified V13_P0_FAST_4e3ba52418180e directory under MyDrive/EAAR/results. It is read-only throughout. Keep RUN_TAG unchanged to resume. Use exact normalized Parquets and raw ZIP from the original experiment. The notebook runs 48 new folds, with optional single-fold smoke and condition subsets. Results live under a separate V13_PRECISION_CONFIRM fingerprint folder, in seed/condition subfolders. No 9101 refits.

The continuation uses frozen V13-P0 scoring, additionally performs three validation-only V11 operating-point matches and two release timing ablations on the same score per new fold. Pilot has no matched ablations; do not conflate them with its results. Reports separate pilot and replay replication, then pool 72 original benchmark folds. All original V11 references for all 3 seeds are bundled. The prior pilot's original code/inputs/parameters plus stage/metric parity are reverified. Only new seed checkpoints accepted in the continuation. A completed fold has its source checksum and actual parity checks in final reports.

The matching rules compare realized *validation* recall, rate or precision; actual test results need not match. The held-out Pareto plot is descriptive. Repeated replay seeds do not add independent scenarios; cluster bootstrap uses 8 scenario clusters. See the fixed protocol before publishing.

CLI (after staging verified data):
    python run_confirm.py --normalized /local/normalized --raw-features /local/raw_features --out /local/confirm/9102/independent --archive /drive/confirm/9102/independent --cache /local/cache --condition independent --seed 9102
    python aggregate_confirm.py --root /drive/confirm --pilot /drive/V13_P0_FAST_4e3ba52418180e
