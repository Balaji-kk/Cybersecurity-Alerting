# EDAR AI: archived-outcome verification

Companion to **AI-Based Cybersecurity Alerting Under Delayed Telemetry: Budget-Constrained Score Fusion and Evidence-Driven Reassessment**.

This package verifies and regenerates descriptive results from the previously frozen EDAR V13 archive. It does not train models, select thresholds, replay telemetry or claim an independent full reproduction. The EDAR manuscript and the EADD companion share archived experiments.

## Inputs

- [Frozen EDAR V13 archive and verification instructions](../edar-v13/README.md)
- [Download the original verification ZIP](../edar-v13/verification/ISDFS_2027_EADD_Verification_Archive.zip)
- ZIP SHA-256: `b8e53b5c4ed5f23b089fa88ebe7f98dda0f2984ec35e8642a98a78a7e696b0e5`
- SHA-256 of unpacked `SHA256SUMS.json`: `8c85712c123555f713364734c8461ebf39c1aaffe49348394e60b123d2dbe888`

Download and extract the original ZIP into a separate directory. Verify its hash using, for example, `sha256sum ISDFS_2027_EADD_Verification_Archive.zip` (Linux) or `shasum -a 256 ISDFS_2027_EADD_Verification_Archive.zip` (macOS). The archive contains frozen model/policy code, aggregate and stage-level outcomes, and pilot checkpoints; exact normalized Parquets and the raw wrapper are not redistributed.

## Reproduce and verify

Run from this directory in a Python 3.12 environment:

```bash
python -m pip install -r requirements.txt
python verify_edar.py --archive /path/to/unpacked-verification --out reproduced
```

The verifier checks all 148 file hashes against the pinned original manifest, generates nine CSVs and three figures through `derive_archived_results.py`, and compares every cell in the nine CSVs to the expected snapshots (exact nonnumeric values and numeric tolerance). It checks that the figures were generated, not their pixel-for-pixel identity across platforms. Choose an output directory outside the input archive.

The derivation can also be run without the snapshot check:

```bash
python derive_archived_results.py --archive /path/to/unpacked-verification --out reproduced
```

The archived-outcome analysis includes stage-set union/complementarity, budget-stage gains and losses, paired stage overlap, pilot winner attribution, pooled scenario/regime breakdowns, validation-to-test budget transfer and release dynamics. The expected CSVs are serialized in `expected_derived_results.json`. The target-aware Decision Complementarity Audit (DCA) is implemented in `decision_complementarity.py`. It preserves aligned deadline-credited stage identities and classifies additional standalone credit, realized complementary gains, anchor losses, fusion-only gains, and unconverted complements. It reports target shortfall (default 80% mapped-stage recall), retention, conversion and paired conservative false-release deltas for each cohort/budget/fusion; zero-denominator ratios are undefined (empty CSV cells). The standalone union is descriptive, not a jointly feasible oracle. DCA is offline evaluation, not an online routing or threshold selection rule. Synthetic edge cases are checked before derivation. No raw telemetry or new training/replay outcomes are added.

For the earlier integrity, timing, attribution and endpoint checks, use the scripts in the extracted original archive as documented in its README. In particular, the endpoint verifier checks counts and exposure; regenerating emitted events requires the original exact inputs and a full replay as described there.

**Interpretation boundary:** passing these checks verifies the consistency and reproducibility of archive-derived summaries. It does not establish new data generalization, independent model execution, or superiority of the proposed algorithm.
