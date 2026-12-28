import json
import numpy as np
import run_v9 as m
from test_v5 import fixture
from test_v7 import test_pool_and_causality,test_samples,test_checkpoint

def test_stage_weighting():
    d=dict(y=np.array([True]*5+[False]*2),stage=np.array([0,0,0,0,1,-1,-1]))
    ix=np.arange(7);raw=np.ones(7)
    a=m.weights(d,ix,raw,False);b=m.weights(d,ix,raw,True)
    assert np.isclose(a[:4].sum()/a[4],4)
    assert np.isclose(b[:4].sum(),b[4])
    assert np.isclose(a[:5].sum(),b[:5].sum()) and np.isclose(b[5:].sum(),.75)

def test_timer_and_no_leak():
    d=dict(arr=np.array([29,30,31,60,61]),entity=np.array(['h']*5),src=np.array([0,1,2,0,1]),
           y=np.array([False,True,False,True,False]),unknown=np.zeros(5,bool),stage=np.array([-1,0,-1,1,-1]),
           first=np.array([30,60]),physical={0,1},hours=1.,all_stages=2)
    p=np.array([.99,.2,.2,.8,.8])
    b=m.timer_windows(d,p,p,p,p,300,30)
    assert b['time'].tolist()==[30,60,90,120,150,180,210]
    assert b['right'].tolist()==[1,3,5,5,5,5,5]
    assert b['fresh'].tolist()==[True,True,True,False,False,False,False]
    e={**d,'y':~d['y'],'unknown':~d['unknown'],'stage':np.full(5,-1)}
    c=m.timer_windows(e,p,p,p,p,300,30)
    for k in ('raw_scores','density','time','right','fresh'):assert np.array_equal(b[k],c[k]),k
    refs=m.fit_rank([b])
    for k in m.transform(b,refs):assert np.array_equal(m.transform(b,refs)[k],m.transform(c,refs)[k])

def test_policies():
    # One weak event initiates; stronger new evidence confirms at t+60.
    t=np.arange(30,211,30);h=np.zeros(len(t),int);r=np.array([1,1,2,2,2,2,2]);fresh=np.array([True,False,True,False,False,False,False])
    s=np.array([.83,.83,.96,.96,1.1,1.1,1.1])
    # Adaptive may release below high threshold with new evidence and improvement.
    a=m.decisions(s,t,h,r,fresh,1.,60,2);assert a[0].tolist()==[2] and a[2]==1 and a[5]==1,a
    # Fixed wait releases exactly 120 seconds later even without fresh telemetry.
    a=m.decisions(s,t,h,r,fresh,1.,60,1);assert a[0].tolist()==[4] and a[2]==1,a
    a=m.decisions(s,t,h,r,fresh,1.,60,0);assert len(a[0])==0,a
    # No new evidence: adaptive expires after at most two reviews.
    s=np.full(len(t),.85);r=np.ones(len(t),int);fresh=np.array([True]+[False]*(len(t)-1))
    a=m.decisions(s,t,h,r,fresh,1.,60,2);assert len(a[0])==0 and a[1:4]==(1,2,1),a
    # Strong fresh evidence releases immediately.
    s[0]=1.2;a=m.decisions(s,t,h,r,fresh,1.,60,2);assert a[0].tolist()==[0] and a[4]==1

def test_fold():
    d={str(i):m.v5.replay(*fixture(str(i)),9101+i,'independent') for i in range(8)}
    res=m.fold(d,'0',9101);rows=res['rows'];assert len(rows)==len(m.FAMILIES)*len(m.BUDGETS)
    assert len(res['audit'])==4
    for a in res['audit']:
        assert a['fitting_scenario'] in a['outer_train'].split(';')
        assert a['fitting_scenario'] not in a['outer_validation'].split(';')+[a['test']]
        assert a['positive']==a['available_positive']
        assert np.isclose(a['stage_mass_min'],a['stage_mass_max'])
    for r in rows:
        assert r['validation_worst_fa']<=r['budget']+1e-9
        assert r['hits']+r['miss_unavailable']+r['miss_bin_deadline']+r['miss_policy']==r['mapped_stages']
        if r['policy'] not in m.FAMILIES[:2]:
            assert r['validation_precision']>=.85-1e-9
            assert r['immediate_releases']+r['deferred_releases']==r['emitted']
            assert r['reassessment_checks']<=2*r['pending_started']
    # V7 unchanged control exact comparison on the same split.
    val=['1','2','3'];model=m.v7.fit_enriched([d[n] for n in ['4','5','6','7']]);sets={}
    for n in val+['0']:
        p,q=m.v7.predict_enriched(d[n],model);sets[n]={g:m.v7.windows(d[n],p,q,*g) for g in m.v7.GRIDS}
    for r in rows:
        if r['policy']=='rolling_pool_enriched':
            z=m.v7.select_rolling(sets,val,'0','pool',r['budget'])
            assert all(r[k]==z[k] for k in ('hits','false_alerts','threshold','width','hop','cooldown'))
    json.dumps(res,allow_nan=False)

if __name__=='__main__':
    test_pool_and_causality();test_samples();test_checkpoint();test_stage_weighting()
    test_timer_and_no_leak();test_policies();test_fold()
    print('7 checks passed: V7 parity, stage weights, causal timer grid, inference label independence, bounded review, complete fixture fold and configuration isolation.')
