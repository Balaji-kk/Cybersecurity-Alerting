"""Synthetic check of new matching and seed continuation. No real performance claim."""
import json,tempfile
from pathlib import Path
from unittest.mock import patch
import aggregate_confirm as ag
import numpy as np
import pandas as pd
import fusion_p0 as p
import matched_confirm as mc
import run_confirm as rc
from test_v5 import fixture
from test_v11 import synth_features
from aggregate_confirm import paired

def main():
    seed=9102;test='fox'
    data={}
    for j,n in enumerate(rc.NAMES):
        df,st=fixture(n);data[n]=p.aligned_replay(df,st,seed+j*10000,'independent',synth_features(df))
    train,val=p.split(data,test)
    model,tc,total,_=p.fit_selected([data[n] for n in train],p.MODELS)
    es={n:p.predict_selected(data[n],model,tc,total) for n in val+[test]}
    res,_=p.sweep(data,es,test,seed)
    ex,_=mc.evaluate_matched(data,es,test,seed,res);res.update(ex)
    assert len(ex['matching_audit'])==5
    # Selection is independent of test labels and attribution.
    df,st=fixture(test);ft=synth_features(df);df['label_status']='unknown';df['stage_id']=None
    alt=dict(data);alt[test]=p.aligned_replay(df,st,seed,'independent',ft)
    z,_=p.sweep(alt,es,test,seed);extra,_=mc.evaluate_matched(alt,es,test,seed,z)
    assert ex['matching_audit']==extra['matching_audit']
    for a,b in zip(ex['matched_rows'],extra['matched_rows']):assert a['emitted']==b['emitted']
    # Synthetic reference only, actual run checks frozen historical refs.
    ref=pd.DataFrame(r for r in res['rows'] if r['policy']==p.A).assign(condition='independent')
    ref=ref[pd.read_csv(rc.HERE/'v11_anchor_full_reference.csv').columns]
    sr=pd.DataFrame(r for r in res['details'] if r['policy']==p.A).assign(condition='independent')
    sr=sr[pd.read_csv(rc.HERE/'v11_anchor_full_stage_reference.csv').columns]
    rc.SEED=seed;aa,bb=rc.validate(res,test,'independent',ref,sr)
    assert aa.all_match.all() and bb.all_match.all()
    json.dumps(res,allow_nan=False)
    C=pd.DataFrame(res['rows']).assign(condition='independent');D=pd.DataFrame(res['details']).assign(condition='independent')
    x=C[(C.policy==p.SECONDARY)&(C.budget==1.)];y=C[(C.policy==p.A)&(C.budget==.1)]
    dx=D[(D.policy==p.SECONDARY)&(D.budget==1.)];dy=D[(D.policy==p.A)&(D.budget==.1)]
    out,q=paired(x,y,dx,dy,np.random.default_rng(1));assert out['net']==out['rescued']-out['lost']
    # zero-alert precision match cannot be used as precision evidence
    no=dict(validation_recall=0.,validation_fa=0.,validation_worst_fa=0.,validation_precision=None,validation_emitted=0,objective=0.,threshold=1e30)
    target=dict(validation_recall=.5,validation_fa=.1,validation_precision=.9)
    assert mc.choose([no],'anchor_precision_matched',target) is None
    assert mc.choose([no],'anchor_recall_matched',target) is None
    assert mc.choose([no],'anchor_rate_matched',target)==no
    # Exercise actual paper-facing aggregation on two synthetic partial cohorts.
    C0=C.copy();C0['seed']=9101;D0=D.copy();D0['seed']=9101
    M=pd.DataFrame(ex['matched_rows']).assign(condition='independent')
    MD=pd.DataFrame(ex['matched_details']).assign(condition='independent')
    MA=pd.DataFrame(ex['matching_audit']).assign(condition='independent')
    prov=pd.DataFrame([dict(condition='independent',test=test,seed=s) for s in (9101,9102)])
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with patch.object(ag,'load',return_value=(pd.concat([C0,C]),pd.concat([D0,D]),aa,bb,M,MD,MA,pd.DataFrame(),prov)):
            status=ag.report(root,root)
        assert status['folds']==2 and status['new_folds']==1 and not status['full_complete']
        assert (root/'matched_comparisons.csv').is_file() and (root/'paired_cluster_bootstrap.csv').is_file()
    print('9102 fixture: original 20 rows; 5 matched/release selections; test-label invariance; seed-specific parity; paired bootstrap and no-alert checks passed')
if __name__=='__main__':main()
