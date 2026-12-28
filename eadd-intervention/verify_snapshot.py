"""Verify archived outputs, not the underlying raw telemetry or full model replay."""
import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    checks=json.loads((ROOT/"SHA256SUMS.json").read_text())
    for path,expected in checks.items():
        assert sha(ROOT/path)==expected,path
    ident=json.loads((ROOT/"inputs/experiment_identity.json").read_text())
    for name,expected in ident["code"].items():
        assert sha(ROOT/"frozen_code"/name)==expected,name
    res=ROOT/"results"
    parity=pd.read_csv(res/"historical_parity.csv")
    assert len(parity)==330 and parity["all_match"].all()
    detail=pd.read_csv(res/"stage_interventions.csv")
    assert len(detail)==1980
    sums=pd.read_csv(res/"eligibility_summary.csv")
    for z in sums.itertuples(index=False):
        sub=detail[(detail.width==z.width)&(detail.reference_hop==z.reference_hop)&(detail.arm==z.arm)]
        if z.condition!="all":sub=sub[sub.condition==z.condition]
        assert len(sub)==z.observations
        assert int(sub.available.sum())==z.available
        assert int(sub.window_available.sum())==z.feasible
        assert len(sub)-z.available==z.unavailable
        assert z.available-z.feasible==z.window_deadline
        assert abs(z.feasible/len(sub)-z.relaxed_ceiling)<1e-12
    status=json.loads((res/"scored_status.json").read_text())
    assert status["complete"] and status["completed_folds"]==status["expected_folds"]==48
    assert status["completed_mapped_stage_observations"]==status["expected_mapped_stage_observations"]==330
    scenarios={"fox","harrison","russellmitchell","santos","shaw","wardbeck","wheeler","wilson"}
    for seed in (9104,9105):
        for condition in ("independent","correlated","outage"):
            shard=res/"scored"/str(seed)/condition
            assert {f.stem for f in shard.glob("*.json") if f.name!="config.json"}==scenarios
    for fp in (res/"scored").glob("*/*/config.json"):
        cfg=json.loads(fp.read_text())
        assert cfg["code_sha"]==sha(ROOT/"scored_intervention.py")
        assert cfg["diagnostic_sha"]==sha(ROOT/"diagnostic_intervention.py")
        assert cfg["data"]==ident["data"]
        assert cfg["reference_code"]==ident["code"]
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        (tmp/"stage_interventions.csv").write_bytes((res/"stage_interventions.csv").read_bytes())
        subprocess.run([sys.executable,str(ROOT/"aggregate_intervention.py"),"--root",str(res/"scored"),"--out",str(tmp)],check=True,capture_output=True,text=True)
        assert json.loads((tmp/"scored_status.json").read_text())==json.loads((res/"scored_status.json").read_text())
        for name in ["scored_fold_results.csv","scored_stage_details.csv","scored_summary.csv","scored_fold_progress.csv","scored_paired_stage_changes.csv","scored_reason_transitions.csv"]:
            assert_frame_equal(pd.read_csv(tmp/name),pd.read_csv(res/name),check_exact=False,rtol=1e-12,atol=1e-12)
    print("Verified public snapshot: 330 historical parity records, 48 new diagnostic folds, 48/48 scored folds (330 mapped-stage observations). No raw replay or model fitting was performed.")
if __name__=="__main__":main()
