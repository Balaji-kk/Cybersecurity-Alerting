import io,json,zipfile,csv
import numpy as np
import pandas as pd
import run_v11 as m
import prepare_raw_v11 as raw
from test_v5 import fixture
from test_v9 import test_stage_weighting,test_timer_and_no_leak,test_policies

def test_exact_join():
    j={'id':'event-1','rule':{'description':'ordinary auth event','level':5,'id':'1234','frequency':3},
       'decoder':{'name':'pam'},'predecoder':{'program_name':'sshd'},'full_log':'service stopped; login failed',
       'agent':{'name':'host-a','ip':'10.0.0.2'},'data':{'srcip':'10.0.0.3'}}
    a={'AnalysisComponent':{'AnalysisComponentName':'anomaly','AnalysisComponentType':'detector'},
       'LogData':{'RawLogData':['session started'],'LogLinesCount':1}}
    wr=io.StringIO();w=csv.DictWriter(wr,fieldnames=['time','name','host','short','event_label','time_label'])
    w.writeheader();w.writerow(dict(time=100,name='Wazuh: ordinary auth event',host='h',short='generic',event_label='hidden',time_label='hidden'))
    w.writerow(dict(time=101,name='anomaly',host='h',short='other',event_label='-',time_label='-'))
    wa=io.BytesIO();aa=io.BytesIO()
    with zipfile.ZipFile(wa,'w') as z:
        z.writestr('fox_wazuh.json',b'The average number\n'+json.dumps(j).encode()+b'\n')
        z.writestr('fox_aminer.json',json.dumps(a)+'\n')
    with zipfile.ZipFile(aa,'w') as z:z.writestr('alerts_csv/fox_alerts.txt',wr.getvalue())
    df=pd.DataFrame([dict(alert_id='a',scenario='fox',source='wazuh',entity='h',category='generic',event_time=100,
                          severity=5/15,severity_raw=5,provenance_id='fox_wazuh.json:1:id=event-1'),
                     dict(alert_id='b',scenario='fox',source='aminer',entity='h',category='other',event_time=101,
                          severity=np.nan,severity_raw=np.nan,provenance_id='fox_aminer.json:0')])
    with zipfile.ZipFile(wa) as z,zipfile.ZipFile(aa) as q:
        out,audit=raw.process_scenario(df,z,q,'fox')
    assert audit['matched_rows']==2 and audit['skipped_summary_lines']==1
    assert list(out.columns)==['alert_id',*raw.ALL_FEATURES]
    assert out.loc[0,'lifecycle_stop']==1 and out.loc[0,'failure_state']==1 and out.loc[0,'vendor_rule']=='1234'
    assert out.loc[1,'lifecycle_start']==1
    # IDs, addresses, full paths and injected ground-truth fields are ignored.
    changed={**j,'id':'other','agent':{'name':'new','ip':'8.8.8.8'},'attack_label':'test',
             'data':{'srcip':'9.9.9.9'},'location':'scenario_file'}
    assert all((x==y) or (isinstance(x,(float,np.floating)) and isinstance(y,(float,np.floating)) and np.isnan(x) and np.isnan(y))
               for x,y in zip(raw.extract(j,'wazuh'),raw.extract(changed,'wazuh')))
    bad=df.copy();bad.loc[0,'category']='mismatch'
    try:
        with zipfile.ZipFile(wa) as z,zipfile.ZipFile(aa) as q:raw.process_scenario(bad,z,q,'fox')
    except ValueError:pass
    else:raise AssertionError('Provenance check did not reject mismatch')

def synth_features(df):
    # Fixtures only, never used to claim real accuracy.
    out=pd.DataFrame({'alert_id':df.alert_id})
    for k in raw.RAW_CAT:out[k]='__missing__'
    out['vendor_rule']=np.where(np.arange(len(df))%4==0,'100','101')
    for k in raw.RAW_NUM:out[k]=np.nan
    for k in raw.TEXT_NUM:out[k]=0.
    out['message_length']=np.log1p(np.arange(len(df))%7)
    out['lifecycle_start']=np.arange(len(df))%2
    return out

def test_replay():
    df,st=fixture('x');ft=synth_features(df)
    for cond in m.CONDITIONS:
        a=m.replay_payload(df,st,71,cond,ft);b=m.v5.replay(df,st,71,cond)
        for k in ('arr','y','unknown','stage','context','basic','entity','cats'):assert np.array_equal(a[k],b[k])
        q=df.copy();q['label_status']='unknown';q['stage_id']=None
        z=m.replay_payload(q,st,71,cond,ft)
        for k in ('raw_cats','raw_num','raw_text'):
            if k=='raw_cats':assert np.array_equal(a[k],z[k])
            else:assert np.array_equal(a[k],z[k],equal_nan=True)
        for s,t in zip(a['signatures'],z['signatures']):assert np.array_equal(s,t)

def test_fold():
    data={}
    for i in range(8):
        df,st=fixture(str(i));data[str(i)]=m.replay_payload(df,st,9101+i,'independent',synth_features(df))
    res=m.fold(data,'0',9101);assert len(res['rows'])==24
    assert len(res['overlap'])==18 and len(res['rank'])==36
    old={(r['policy'],r['budget']):r for r in m.v9.fold(data,'0',9101)['rows']}
    for r in res['rows']:
        assert r['validation_worst_fa']<=r['budget']+1e-9 and r['validation_precision']>=.85-1e-9
        assert r['hits']+r['miss_unavailable']+r['miss_bin_deadline']+r['miss_policy']==r['mapped_stages']
        if r['policy'] in m.FAMILIES[:2]:
            o=old[r['policy'],r['budget']]
            for k in ('hits','false_alerts','emitted','width','hop','cooldown','threshold'):assert r[k]==o[k],(r['policy'],k)
    json.dumps(res,allow_nan=False)

if __name__=='__main__':
    test_stage_weighting();test_timer_and_no_leak();test_policies();test_exact_join();test_replay();test_fold()
    print('6 V11 checks passed: stage weights, timer causality, baseline policy checks, exact provenance join/rejection, replay invariance and full held-out V9 control parity.')
