"""Integrity and completion audit; no model imports or training."""
import csv, hashlib, json
from pathlib import Path
D=Path(__file__).resolve().parent
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(n): return json.loads((D/n).read_text())
def rows(n):
    with (D/"sources"/n).open(newline="") as f: return list(csv.DictReader(f))
manifest=read("SHA256SUMS.json")
for n,h in manifest.items():
    assert digest(D/n)==h, ("package hash mismatch",n)
identity=read("sources/experiment_identity.json")
assert len(identity["code"])==28
for n,h in identity["code"].items():
    assert digest(D/"frozen_code"/n)==h, ("frozen code hash mismatch",n)
c=read("sources/completion_status.json")
assert c["full_complete"] and c["pilot_complete"] and c["replication_complete"]
assert (c["folds"],c["new_folds"],c["benchmark_rows"],c["metric_parity"],c["stage_parity"],c["independent_scenario_clusters"])==(72,48,1440,288,1980,8)
p=rows("fold_provenance.csv")
keys={(r["condition"],r["test"],r["seed"]) for r in p}
assert len(p)==len(keys)==72 and sum(r["seed"]!="9101" for r in p)==48
assert len(rows("combined.csv"))==1440 and len(rows("stage_details.csv"))==9900
for name,n in [("control_parity.csv",288),("stage_parity.csv",1980)]:
    a=rows(name)
    assert len(a)==n and all(r["all_match"].lower()=="true" for r in a)
print(f"PASS: {len(manifest)} packaged files, 28 frozen code hashes, 72 completed folds, 1440 benchmark rows, 288 metric and 1980 stage parity rows.")
