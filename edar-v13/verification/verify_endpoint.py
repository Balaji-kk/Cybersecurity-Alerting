"""Independently check archived FA/h endpoints; no fitting or replay.

Optional --normalized checks exact Parquet SHA-256 and reconstructs scenario
exposure from the original merged event timestamps (requires pandas/pyarrow).
Otherwise exposure is read from the published independently derived CSV.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
S = ROOT / "sources"
KEY = ["condition", "test", "seed", "policy", "budget"]
FIELDS = ["hours", "false_alerts", "strict_false_alerts", "emitted",
          "fa_per_h", "evidence_precision"]

def equal(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    return math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-12)

def verify(normalized=None):
    identity = json.loads((S / "experiment_identity.json").read_text())
    exposure_path = ROOT / "scenario_exposure.csv"
    if normalized:
        for name, expected in identity["data"].items():
            with (normalized/name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
        alerts = pd.read_parquet(normalized/"alerts.parquet", columns=["alert_id","scenario","event_time"])
        labels = pd.read_parquet(normalized/"labels.parquet", columns=["alert_id"])
        merged = alerts.merge(labels, on="alert_id", validate="one_to_one")
        assert len(merged) == len(alerts) == len(labels)
        ex = merged.groupby("scenario").event_time.agg(["min","max","count"]).reset_index()
        ex["duration_seconds"] = ex["max"] - ex["min"]
        ex["hours"] = ex.duration_seconds / 3600
        ex = ex[["scenario","count","duration_seconds","hours"]]
        if exposure_path.exists():
            saved = pd.read_csv(exposure_path)
            pd.testing.assert_frame_equal(ex, saved, check_dtype=False, rtol=1e-11)
        else:
            ex.to_csv(exposure_path,index=False)
    else:
        ex = pd.read_csv(exposure_path)
    hours = ex.set_index("scenario").hours
    assert len(hours) == 8 and (hours > 0).all()
    core = pd.read_csv(S/"combined.csv")
    matched = pd.read_csv(S/"matched_results.csv")
    assert len(core) == 1440 and not core.duplicated(KEY).any()
    for name, frame in [("core",core),("matched",matched)]:
        for r in frame.itertuples():
            assert equal(r.hours,hours[r.test]), (name,r.test,r.seed)
            assert 0 <= r.strict_false_alerts <= r.false_alerts <= r.emitted
            assert equal(r.fa_per_h,r.false_alerts/r.hours)
            assert equal(r.evidence_precision, (r.emitted-r.false_alerts)/r.emitted if r.emitted else float("nan"))
    ck = []
    for p in sorted((ROOT/"pilot").glob("*/9101_*.json")):
        for row in json.loads(p.read_text())["rows"]:
            ck.append(dict(row,condition=p.parent.name))
    pilot = pd.DataFrame(ck)
    joined = pilot.merge(core,on=KEY,suffixes=("_checkpoint","_archived"),validate="one_to_one")
    assert len(joined) == len(pilot) == len(core[core.seed==9101]) == 480
    for f in FIELDS:
        assert all(equal(a,b) for a,b in zip(joined[f+"_checkpoint"],joined[f+"_archived"])),f
    ops = pd.read_csv(S/"paper_operating_points.csv")
    for r in ops.itertuples():
        x = core[(core.policy==r.policy)&(core.budget==r.budget)]
        if r.scope=="pilot": x=x[x.seed==9101]
        elif r.scope=="replication": x=x[x.seed.isin([9102,9103])]
        elif r.scope!="pooled": x=x[x.seed==int(r.scope)]
        if r.condition!="all": x=x[x.condition==r.condition]
        h=x.hours.sum(); f=x.false_alerts.sum(); e=x.emitted.sum()
        calc=dict(folds=len(x),false_alerts=f,emitted=e,fa_per_h=f/h,
                  strict_fa_per_h=x.strict_false_alerts.sum()/h,
                  worst_test_fa=x.fa_per_h.max(),
                  evidence_precision=(e-f)/e if e else float("nan"),
                  test_budget_violations=(x.false_alerts/x.hours>x.budget+1e-9).sum())
        for k,v in calc.items():
            assert equal(v,getattr(r,k)),(r.scope,r.condition,r.policy,r.budget,k)
    rep=core[(core.seed!=9101)&(core.budget==1)]
    headline={}
    for p in ["raw_semantic_stage_balanced","p0_anchor_preferred_fusion"]:
        x=rep[rep.policy==p]; assert len(x)==48
        h=x.hours.sum(); f=x.false_alerts.sum(); st=x.strict_false_alerts.sum(); e=x.emitted.sum()
        headline[p]=dict(folds=len(x),hours=float(h),false_releases=int(f),
                         strict_false_releases=int(st),unknown_containing_false_releases=int(f-st),
                         emitted=int(e),fa_per_h=float(f/h),evidence_precision=float((e-f)/e))
    print(json.dumps(dict(source="hash-verified normalized inputs" if normalized else "derived scenario_exposure.csv",
        scenarios=int(len(hours)),normalized_record_count=int(ex["count"].sum()),
        core_rows=len(core),matched_rows=len(matched),pilot_checkpoint_rows=len(joined),
        operating_point_rows=len(ops),replication_B1=headline,
        boundary="Archived release counts checked for arithmetic and consistency; release indices and event attribution not independently regenerated."),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--normalized",type=Path)
    verify(p.parse_args().normalized)
