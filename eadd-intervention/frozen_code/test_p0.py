"""Synthetic checks; no claim of real AIT-ADS improvement."""
import copy,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import fusion_p0 as p
import run_p0 as runner
import run_v9 as v9
import run_v11 as v11
from test_v5 import fixture
from test_v11 import synth_features
from aggregate_p0 import aggregate

def fixture_data():
    data={}
    for j,n in enumerate(runner.NAMES):
        df,st=fixture(n)
        data[n]=p.aligned_replay(df,st,9101+j*10000,'independent',synth_features(df))
    return data

def test_tails():
    refs=[np.array([0.,1.,1.,2.]),np.array([0.,1.])]
    np.testing.assert_allclose(p.v10.tail_fraction(np.array([1.,2.]),refs),[(4/5+2/3)/2,(2/5+1/3)/2])
    assert p.rank(np.array([3.]),refs)[0]>p.rank(np.array([2.]),refs)[0]
    out={p.A:np.array([1.,2.]),p.STRUCT:np.array([3.,1.]),p.SPARSE:np.array([0.,3.])}
    np.testing.assert_array_equal(p.candidates_rank(out,p.PRIMARY),[3.,3.])
    np.testing.assert_allclose(p.candidates_rank(out,p.SECONDARY),[3-p.PENALTY,3-p.PENALTY])

def test_exact(data):
    train,val=p.split(data,'fox');fit=[data[n] for n in train]
    legacy=p.v9.fit_pair(fit);enriched=p.v11.fit_enriched(fit)
    models,tc,total,audit=p.fit_selected(fit,p.MODELS)
    assert all(a['positive']==a['available_positive'] for a in audit)
    es={}
    for n in val+['fox']:
        expected=p.v11.predict_enriched(data[n],enriched);sparse=p.v9.predict_pair(data[n],legacy)
        es[n]=p.predict_selected(data[n],models,tc,total)
        for m,ref in [(p.A,expected[-1]),(p.B,expected[1]),(p.C,sparse[1])]:
            np.testing.assert_array_equal(es[n][m],ref,err_msg=m)
        only,ct,tt,_=p.fit_selected(fit,[p.B]) if n=='fox' else (None,None,None,None)
        if only is not None:np.testing.assert_array_equal(p.predict_selected(data[n],only,ct,tt)[p.B],es[n][p.B])
    print('Exact original V11 event scores: A/B/C match',flush=True)
    return es

def test_zero_alert(data,es):
    test='fox';_,val=p.split(data,test)
    sets={n:{g:p.bins(data[n],es[n],g) for g in p.GRIDS} for n in val+[test]}
    ranks={n:{g:{p.PRIMARY:np.zeros(len(sets[n][g]['time']))} for g in p.GRIDS} for n in val+[test]}
    config=dict(width=300,hop=30,cooldown=60,threshold=1e30)
    chosen,record=p.select_matched(sets,ranks,val,p.PRIMARY,.1,config,{})
    assert record['validation_emitted']==0 and chosen['validation_precision']==1.0
    b=sets[test][(300,30)]
    met,_=p.v9.evaluate(b,ranks[test][(300,30)][p.PRIMARY],chosen['threshold'],60,0)
    assert met['emitted']==0 and met['evidence_precision'] is None
    print('Zero-alert threshold feasibility and undefined test precision passed',flush=True)

def test_cache(data,es):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp);ident={'rows':len(es['fox'][p.A]),'row_sha':data['fox']['_row_sha'],'tail_sha':p.TAIL_SHA,'model':p.A}
        a=es['fox'][p.A];assert runner.put_score(path,ident,a,.1)
        np.testing.assert_array_equal(runner.get_score(path,ident),a)
        assert runner.get_score(path,dict(ident,row_sha='changed')) is None
        assert runner.get_score(path,dict(ident,tail_sha='changed')) is None
        f=path/(runner.cf.key(ident)+'.npy');f.write_bytes(b'broken')
        assert runner.get_score(path,ident) is None
    print('Numeric cache round-trip, changed alignment/ties rejected, corruption rejected',flush=True)

def test_sweep(data,es):
    res,t=p.sweep(data,es,'fox',9101);assert len(res['rows'])==20
    # Original anchor control evaluated separately using the precise V11 rank+selector.
    train,val=p.split(data,'fox');sets={n:{g:p.bins(data[n],es[n],g) for g in p.GRIDS} for n in val+['fox']}
    r={n:{} for n in sets}
    for g in p.GRIDS:
        bs={n:sets[n][g] for n in sets}
        refs=p.refs_by_name(bs,{n:bs[n]['raw_scores'][:,0] for n in sets},val)
        for n in sets:r[n][g]={p.A:p.rank(bs[n]['raw_scores'][:,0],refs)}
    for budget in p.BUDGETS:
        cfg=v9.select(sets,r,val,p.A,budget,{})
        got=next(x for x in res['rows'] if x['policy']==p.A and x['budget']==budget)
        assert all(got[k]==v for k,v in cfg.items())
    # Test labels may alter attribution but not any selected parameter or number of emitted alerts.
    df,st=fixture('fox');ft=synth_features(df);df['label_status']='unknown';df['stage_id']=None
    alt=dict(data);alt['fox']=p.aligned_replay(df,st,9101,'independent',ft)
    assert alt['fox']['_row_sha']==data['fox']['_row_sha']
    z,_=p.sweep(alt,es,'fox',9101)
    for a,b in zip(res['rows'],z['rows']):
        for k in ('policy','budget','width','hop','cooldown','threshold','validation_recall','validation_precision','emitted'):
            assert a[k]==b[k],k
    # create fixture reference from identical baseline outcomes (real run uses bundled V11 reference).
    ref=pd.DataFrame(r for r in res['rows'] if r['policy']==p.A).assign(condition='independent')
    ref=ref[pd.read_csv(runner.HERE/'v11_anchor_reference.csv').columns]
    sr=pd.DataFrame(r for r in res['details'] if r['policy']==p.A).assign(condition='independent')
    sr=sr[pd.read_csv(runner.HERE/'v11_anchor_stage_reference.csv').columns]
    aa,bb=runner.validate(res,'fox','independent',ref,sr);assert aa.all_match.all() and bb.all_match.all()
    res.update(cache=[],training=[],timing=[dict(test='fox',seed=9101,fold_seconds=1.,xgb_fit_and_matrix_s=.5)])
    json.dumps(res,allow_nan=False)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);loc=root/'local';arc=root/'archive'/'independent'
        runner.commit(res,aa,bb,loc,arc,'fox')
        assert runner.cf.digest(loc/'9101_fox.json')==runner.cf.digest(arc/'9101_fox.json')
        runner.export(loc,arc)
        gate=aggregate(root/'archive',fixture=True)
        assert not gate.pilot_complete.any() and not gate.primary_target.any()
    print('20-row matched fold, held-out-label invariance, checkpoint/parity and partial aggregation passed',flush=True)
if __name__=='__main__':
    test_tails()
    data=fixture_data();es=test_exact(data);test_zero_alert(data,es);test_cache(data,es);test_sweep(data,es)
    print('P0 FIXTURE TESTS PASSED',flush=True)
