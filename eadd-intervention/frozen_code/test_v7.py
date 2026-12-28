import json,tempfile
from pathlib import Path
import numpy as np
import run_v7 as m
from test_v5 import fixture

def test_pool_and_causality():
    d=dict(arr=np.array([29,30,31,60,61]),entity=np.array(['h']*5),src=np.array([0,1,2,0,1]),y=np.array([False,True,False,True,False]),unknown=np.zeros(5,bool),stage=np.array([-1,0,-1,1,-1]),first=np.array([30,60]),physical={0,1},hours=1.,all_stages=2)
    p=np.array([.99,.2,.2,.8,.8]);b=m.windows(d,p,p,300,30)
    assert b['right'].tolist()==[1,3,5]
    assert b['feat'][1,8]<b['feat'][1,0]
    s=np.ones(3);z=m.measure(b,s,.5,0);assert z['hits']==2 and z['false_alerts']==1,z
    z=m.measure(b,s,.5,300);assert z['hits']==0 and z['false_alerts']==1,z
    hit,fa,_=m.credited(b,np.array([1,2]));assert fa==0 and np.isfinite(hit).sum()==2
    e={**d,'y':~d['y'],'unknown':~d['unknown'],'stage':np.full(5,-1)};c=m.windows(e,p,p,300,30);assert np.array_equal(b['feat'],c['feat'])
    c=m.windows(d,p,p,300,0);assert c['time'].tolist()==d['arr'].tolist();assert m.measure(c,np.ones(5),.5,0)['hits']==2

def test_samples():
    d={'y':np.array([True,True,False,False,False]),'unknown':np.array([False,False,False,True,False])};ix,w=m.samples(d,np.random.default_rng(1));assert set(ix)=={0,1,2,4};assert abs(w.sum()-1)<1e-9

def test_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); m.checkpoint(p,{'grids':[(300,30)]});m.checkpoint(p,{'grids':[(300,30)]})
        try:m.checkpoint(p,{'grids':[(900,30)]})
        except ValueError:pass
        else:raise AssertionError('mismatch not detected')

def test_fold():
    d={str(i):m.v5.replay(*fixture(str(i)),9101+i,'independent') for i in range(8)}; rows,diag=m.fold(d,'0',9101);assert len(rows)==len(m.FAMILIES)*len(m.BUDGETS) and len(diag)==4
    assert all(r['validation_worst_fa']<=r['budget']+1e-9 for r in rows);assert all(r['hits']+r['miss_unavailable']+r['miss_bin_deadline']+r['miss_policy']==r['mapped_stages'] for r in rows);assert all(x['train_positives']==x['available_positives'] for x in diag);json.dumps(dict(rows=rows,diagnostics=diag),allow_nan=False)
if __name__=='__main__':
    test_pool_and_causality();test_samples();test_checkpoint();test_fold();print('4 V7 checks passed, including full synthetic held-out fold')
