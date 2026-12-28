"""Controlled one-factor interventions using the frozen semantic anchor only.
Checkpoint each held-out fold; never modify historical result files.
"""
import argparse,gc,hashlib,inspect,json,os,time,sys,importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd

def digest(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main(a):
    code=Path(a.code).resolve();sys.path.insert(0,str(code))
    import run_v5 as v5,run_v7 as v7,run_v9 as v9,run_v10 as v10
    import fusion_p0 as p,anchor_fast as af,prepare_raw_v11 as raw
    from diagnostic_intervention import arrivals
    root=Path(a.inputs);rd=Path(a.raw_features);out=Path(a.out)
    ident=json.loads((root/'experiment_identity.json').read_text())
    for n,h in ident['data'].items():assert digest(root/'normalized'/n)==h,n
    for n,h in ident['code'].items():assert digest(code/n)==h,n
    for n,ver in ident['packages'].items():assert md.version(n)==ver,(n,md.version(n),ver)
    manifest=json.loads((root/'pilot/independent/config.json').read_text())['raw_manifest']
    for n,h in manifest['feature_sha256'].items():assert digest(rd/f'raw_features_{n}.parquet')==h,n
    out.mkdir(parents=True,exist_ok=True)
    config=dict(seed=a.seed,condition=a.condition,code_sha=digest(__file__),diagnostic_sha=digest(Path(__file__).with_name('diagnostic_intervention.py')),data=ident['data'],raw=manifest['feature_sha256'],packages=ident['packages'],base_budget=.1,high_budget=1.,reference_code=ident['code'])
    fp=out/'config.json'
    if fp.exists():assert json.loads(fp.read_text())==config,'Changed configuration; use fresh output'
    else:fp.write_text(json.dumps(config,indent=2))
    # Transform the verified source with one exact edit only: latency scale.
    src=inspect.getsource(v5.replay)
    assert src.count('np.ceil(event+delay)')==1
    src=src.replace('def replay(df, stages, seed, condition):','def replay(df, stages, seed, condition, scale):').replace('np.ceil(event+delay)','np.ceil(event+scale*delay)')
    scope=dict(v5.__dict__);exec(compile(src,'<frozen-scaled-replay>','exec'),scope)
    replay=scope['replay']
    def payload(df,st,seed,scale,ft):
        d=replay(df,st,seed,a.condition,scale)
        f=df.sort_values(['event_time','alert_id']).copy()
        event,keep,delay=arrivals(f,seed,a.condition)
        f['arrival']=np.ceil(event+scale*delay).astype('int64')
        f=f.loc[keep].sort_values(['entity','arrival','alert_id'])
        assert np.array_equal(f.arrival.to_numpy(),d['arr'])
        assert np.array_equal(f.entity.fillna('<missing>').to_numpy(),d['entity'])
        assert np.array_equal(f.label_status.eq('known_positive').to_numpy(),d['y'])
        assert np.array_equal(f.source.to_numpy(),d['cats'][:,0])
        assert len(ft)==len(df) and set(ft.columns)==set(raw.ALL_FEATURES) and df.alert_id.isin(ft.index).all()
        aligned=ft.loc[f.alert_id]
        d['raw_cats']=aligned[list(raw.RAW_CAT)].to_numpy(dtype=object)
        d['raw_num']=aligned[list(raw.RAW_NUM)].to_numpy(dtype=np.float32)
        d['raw_text']=aligned[list(raw.TEXT_NUM)].to_numpy(dtype=np.float32)
        assert not np.isinf(d['raw_num']).any() and not np.isinf(d['raw_text']).any()
        d['stage_keys']=sorted(st.set_index('stage_id').first_positive_time.dropna().index)
        d['_fast_enrich']=v7.enrich(d);d['_fast_counts']=v7.token_counts(d)
        return d
    al=pd.read_parquet(root/'normalized/alerts.parquet',columns=['alert_id','scenario','entity','event_time','source','severity','category'])
    labels=pd.read_parquet(root/'normalized/labels.parquet',columns=['alert_id','label_status','stage_id'])
    st=pd.read_parquet(root/'normalized/stages.parquet')
    df=al.merge(labels,on='alert_id',validate='one_to_one');del al,labels
    names=sorted(df.scenario.unique());assert names==manifest['scenarios']
    todo=[n for n in names if (not a.tests or n in a.tests) and not (out/f'{n}.json').exists()]
    if not todo: print('All requested checkpoints already complete');return
    baseline={};half={}
    for j,n in enumerate(names):
        t=time.perf_counter()
        f=df[df.scenario==n];s=st[st.scenario==n]
        ft=pd.read_parquet(rd/f'raw_features_{n}.parquet').set_index('alert_id',verify_integrity=True)
        seed=a.seed+j*10000
        baseline[n]=payload(f,s,seed,1.,ft)
        half[n]=payload(f,s,seed,.5,ft)
        assert len(baseline[n]['arr'])==len(half[n]['arr'])
        assert baseline[n]['physical']<=half[n]['physical']
        del f,s,ft
        print('REPLAY',a.seed,a.condition,n,round(time.perf_counter()-t,1),flush=True)
    del df,st;gc.collect()
    def calibrated(data,pred,names,val,grid):
        bs={n:af.bins(data[n],pred[n],*grid) for n in names}
        rawscore={n:bs[n]['raw_scores'][:,0] for n in names}
        refs=p.refs_by_name(bs,rawscore,val)
        ranks={n:p.rank(rawscore[n],refs) for n in names}
        return bs,ranks
    def select_fixed(bs,s,val,grid,cd,budget,include=None,limit=None):
        bb=[bs[n] for n in val];ss=[s[n] for n in val]
        cand=set(v9.candidates(bb,ss,budget))
        if include is not None:cand.add(include)
        best=None
        for th in sorted(cand):
            if limit is not None and th>limit:continue
            mm=[v9.evaluate(b,x,th,cd,0)[0] for b,x in zip(bb,ss)]
            r,f=v5.pool(mm);worst=max(m['fa_per_h'] for m in mm);em=sum(m['emitted'] for m in mm)
            fa=sum(m['false_alerts'] for m in mm);prec=1-fa/em if em else 1.
            if worst>budget+1e-9 or prec<v9.PRECISION-1e-9:continue
            rr=np.array([m['recall'] for m in mm]);objective=rr.mean()-.25*rr.std()
            k=(-objective,-r,f,-prec,grid,cd,-th)
            if best is None or k<best[0]:best=(k,th,r,f,worst,prec)
        assert best is not None
        _,th,r,f,worst,prec=best
        return dict(width=grid[0],hop=grid[1],cooldown=cd,threshold=th,validation_recall=r,validation_fa=f,validation_worst_fa=worst,validation_precision=prec)
    def stage_detail(b,s,cfg,n):
        m,ix=v9.evaluate(b,s,cfg['threshold'],cfg['cooldown'],0)
        dd=v9.detail(b,s,ix,cfg['threshold'],0,b['d']['stage_keys'])
        assert sum(x['detected'] for x in dd)==m['hits']
        assert m['miss_unavailable']==sum(x['reason']=='unavailable' for x in dd)
        assert m['miss_bin_deadline']==sum(x['reason']=='window_deadline' for x in dd)
        return m,dd
    for test in todo:
        t0=time.perf_counter()
        train,val=p.split(names,test);scope_names=val+[test]
        t=time.perf_counter()
        models,tc,total,audit=p.fit_selected([baseline[n] for n in train],{p.A})
        print('FIT',a.seed,a.condition,test,round(time.perf_counter()-t,1),flush=True)
        t=time.perf_counter()
        pred={n:p.predict_selected(baseline[n],models,tc,total)[p.A] for n in scope_names}
        hpred={n:p.predict_selected(half[n],models,tc,total)[p.A] for n in scope_names}
        del models,tc
        print('PREDICT',a.seed,a.condition,test,round(time.perf_counter()-t,1),flush=True)
        # Only validation rows are used to select settings.
        sets={n:{} for n in scope_names};ranks={n:{} for n in scope_names}
        for g in v9.GRIDS:
            bs,rs=calibrated(baseline,pred,scope_names,val,g)
            for n in scope_names:sets[n][g]=bs[n];ranks[n][g]={p.A:rs[n]}
        cfg=v9.select(sets,ranks,val,p.A,.1,{})
        g=(cfg['width'],cfg['hop']);cd=cfg['cooldown']
        bs={n:sets[n][g] for n in scope_names};rs={n:ranks[n][g][p.A] for n in scope_names}
        del sets,ranks;gc.collect()
        arms={'baseline':(bs,rs,cfg,.1)}
        # H3 retains geometry, cooldown and calibration. Baseline threshold is feasible at B=1.
        cfg3=select_fixed(bs,rs,val,g,cd,1.,include=cfg['threshold'],limit=cfg['threshold'])
        arms['higher_budget']=(bs,rs,cfg3,1.)
        hb,hr=calibrated(half,hpred,scope_names,val,g);cfg1=select_fixed(hb,hr,val,g,cd,.1)
        arms['half_delay']=(hb,hr,cfg1,.1)
        ng=(g[0],g[1]//2)
        wb,wr=calibrated(baseline,pred,scope_names,val,ng);cfg2=select_fixed(wb,wr,val,ng,cd,.1)
        arms['half_hop']=(wb,wr,cfg2,.1)
        # Arm choices are frozen before reading held-out stage outcomes.
        # Optional diagnostic direction selected solely by validation baseline misses.
        from collections import Counter
        vc=Counter()
        for n in val:
            _,dd=stage_detail(bs[n],rs[n],cfg,n);vc.update(z['reason'] for z in dd)
        candidates=[('unavailable','half_delay'),('window_deadline','half_hop'),('below_threshold','higher_budget'),('decision_or_suppression','baseline')]
        selected=max(candidates,key=lambda x:vc[x[0]])[1] if any(vc[k] for k,_ in candidates) else 'baseline'
        rr=[];dd=[]
        for arm,(bb,ss,c,budget) in arms.items():
            m,d=stage_detail(bb[test],ss[test],c,test)
            assert c['validation_worst_fa']<=budget+1e-9 and c['validation_precision']>=v9.PRECISION-1e-9
            rr.append(dict(test=test,seed=a.seed,condition=a.condition,arm=arm,budget=budget,validation_selected=(arm==selected),train=';'.join(train),validation=';'.join(val),**c,**m))
            dd.extend(dict(test=test,seed=a.seed,condition=a.condition,arm=arm,**x) for x in d)
        # Pair-wise sanity invariants for eligibility; H3 score opportunity must be nondecreasing.
        by={(x['arm'],x['stage_id']):x for x in dd}
        for k in baseline[test]['stage_keys']:
            b=by['baseline',k];h1=by['half_delay',k];h2=by['half_hop',k];h3=by['higher_budget',k]
            assert h1['available']>=b['available'] and h1['window_available']>=b['window_available']
            assert h2['available']==b['available'] and h2['window_available']>=b['window_available']
            assert h3['available']==b['available'] and h3['window_available']==b['window_available']
            assert h3['high_threshold_opportunity']>=b['high_threshold_opportunity']
        result=dict(rows=rr,details=dd,validation_miss_counts=dict(vc),selected=selected,training=audit,seconds=time.perf_counter()-t0)
        tmp=out/f'{test}.tmp';tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(out/f'{test}.json')
        print('COMPLETE',a.seed,a.condition,test,[(r['arm'],r['hits'],r['mapped_stages'],round(r['fa_per_h'],5)) for r in rr],round(result['seconds'],1),flush=True)
        del arms,bs,rs,hb,hr,wb,wr,pred,hpred;gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','code','raw-features','out','condition'):p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--tests',nargs='*')
    main(p.parse_args())
