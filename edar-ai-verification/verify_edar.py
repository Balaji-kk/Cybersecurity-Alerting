"""Verify EDAR archived outcomes and reproduce derived summaries, without fitting or replay."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MANIFEST_SHA256 = "8c85712c123555f713364734c8461ebf39c1aaffe49348394e60b123d2dbe888"


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_archive(root: Path) -> None:
    manifest_file = root / "SHA256SUMS.json"
    require(digest(manifest_file) == MANIFEST_SHA256, "unexpected frozen archive manifest")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    require(len(manifest) == 148, "unexpected manifest entry count")
    for name, expected in manifest.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root), f"unsafe manifest path: {name}")
        require(path.is_file() and digest(path) == expected, f"archive checksum mismatch: {name}")
    print(f"PASS: all {len(manifest)} archived file checksums match the pinned manifest.", flush=True)


def verify_results(out: Path) -> None:
    expected = json.loads((HERE / "expected_derived_results.json").read_text(encoding="utf-8"))
    require(len(expected) == 8, "unexpected derived table count")
    for name, csv_text in expected.items():
        require(Path(name).name == name and name.endswith(".csv"), f"unexpected table name: {name}")
        actual = pd.read_csv(out / name)
        reference = pd.read_csv(io.StringIO(csv_text))
        pd.testing.assert_frame_equal(
            actual, reference, check_dtype=False, check_exact=False,
            rtol=1e-10, atol=1e-12,
        )
        print(f"PASS: {name} ({len(actual)} rows)", flush=True)
    # Figures depend on font and graphics environment; check their generation,
    # not byte-identical rasterization across operating systems.
    for name in ("operating_points.png", "pilot_replication_contrast.png", "pilot_winner_share.png"):
        p = out / name
        require(p.is_file() and p.stat().st_size > 0, f"missing generated figure: {name}")
    print("PASS: all eight derived CSV snapshots agree and all three figures were generated.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True,
                        help="Unpacked V13 verification archive directory (contains SHA256SUMS.json).")
    parser.add_argument("--out", type=Path, required=True,
                        help="Directory for eight reproduced CSVs and three figures.")
    args = parser.parse_args()
    root = args.archive.resolve()
    out = args.out.resolve()
    require(not out.is_relative_to(root), "Write outputs outside the immutable input archive.")
    verify_archive(root)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "derive_archived_results.py"),
                    "--archive", str(root), "--out", str(out)], check=True)
    verify_results(out)
    print("Verification scope: archived-outcome consistency, not an independent model fit or replay.")


if __name__ == "__main__":
    main()
