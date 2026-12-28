import numpy as np, pandas as pd
from run_v5 import *

def fixture(name):
    rows=[]; stages=[]
    for i in range(24):
        t=1000+i*1500; positive=i%4==0
        for j in range(9):
            rows.append(dict(alert_id=f'{name}:{i}:{j}',scenario=name,entity='h'+str(i%2),event_time=t+j*5,source=SOURCES[j%3],severity=.9 if positive else .1,category=('mal' if positive else 'ben')+str(j%3),label_status='known_positive' if positive else 'known_negative',stage_id=f'{name}:{i}' if positive else None))
        if positive: stages.append(dict(stage_id=f'{name}:{i}',first_positive_time=t))
    return pd.DataFrame(rows),pd.DataFrame(stages)

def test_boundaries():
    d=dict(arr=np.array([29,30,31,60]),entity=np.array(['h']*4),src=np.array([0,1,2,0]),y=np.array([False,True,False,True]),unknown=np.zeros(4,bool),stage=np.array([-1,0,-1,1]),first=np.array([30,60]),physical={0,1},hours=1.,all_stages=2)
    b=make_bins(d,np.array([.9,.1,.1,.9]),np.array([.9,.1,.1,.9]),30)
    assert b['cnt'].tolist()==[1,2,1] and b['pos'].tolist()==[False,True,True]
    s=score(b,'event',1); assert metrics(b,s,.5)['hits']==1 and metrics(b,s,.5)['false_alerts']==1
    assert metrics(b,s,calibrate([b],[s],0))['false_alerts']==0
    assert metrics(b,s,1e30)['emitted']==0

def test_causality():
    df,s=fixture('a'); d=replay(df,s,123,'independent'); df2=df.copy();df2['label_status']='unknown';df2['stage_id']=None; z=replay(df2,s,123,'independent');
    for k in ['basic','context','cats','arr']: assert np.array_equal(d[k],z[k]),k
    # A second event cannot enter earlier bin; identical timestamps share the same prefix.
    for x in d['context']: assert (x>=0).all()

def test_fold():
    data={str(i):replay(*fixture(str(i)),9101+i,'independent') for i in range(8)}; rows,diag=fold(data,'0',9101);assert len(rows)==len(FAMILIES)*len(BUDGETS) and len(diag)==2
    import json; json.dumps(dict(rows=rows,diagnostics=diag),allow_nan=False)
    for r in rows:
        assert r['validation_fa']<=r['budget']+1e-9
        assert r['hits']+r['miss_unavailable']+r['miss_bin_deadline']+r['miss_policy']==r['mapped_stages']
        assert r['test'] not in (r['train']+';'+r['validation']).split(';')
        assert r['false_alerts']<=r['emitted']
if __name__=='__main__':
    test_boundaries();test_causality();test_fold();print('3 V5 checks passed (including full synthetic fixture fold)')
