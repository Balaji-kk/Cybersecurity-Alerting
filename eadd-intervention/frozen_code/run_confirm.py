"""Frozen P0 continuation with separately selected matched controls."""
import argparse,json,time,os,uuid,shutil,importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
import fusion_p0 as p
import matched_confirm as mc
import cache_fast as cf
import run_v7 as v7

HERE=Path(__file__).parent
SEED=9101
NAMES=('fox','harrison','russellmitchell','santos','shaw','wardbeck','wheeler','wilson')
PKGS=('numpy','pandas','scipy','scikit-learn','xgboost','numba','pyarrow','orjson')
KEY=['condition','test','seed','policy','budget']
SK=KEY+['stage_id']
TABLES={'rows':'stage_results','details':'stage_details','calibration':'fusion_calibration_audit',
        'thresholds':'threshold_selection_audit','contribution':'fusion_model_contribution','timing':'timing','cache':'score_cache_audit',
        'training':'fit_audit','matched_rows':'matched_results','matched_details':'matched_stage_details','matching_audit':'matching_audit'}

def config(root,rd,condition):
    manifest=json.loads((rd/'manifest.json').read_text())
    data={n:cf.digest(root/n) for n in ('alerts.parquet','labels.parquet','stages.parquet')}
    assert manifest['alerts_sha256']==data['alerts.parquet']
    assert sorted(manifest['feature_sha256'])==list(NAMES)
    for n,h in manifest['feature_sha256'].items():
        assert cf.digest(rd/f'raw_features_{n}.parquet')==h
    return dict(version='v13-precision-confirm-1',condition=condition,seed=SEED,models=list(p.MODELS),
        policies=list(p.POLICIES),budgets=list(p.BUDGETS),geometry=[list(g) for g in p.GRIDS],
        tail_sha=p.TAIL_SHA,data=data,raw_manifest=manifest,
        code={f.name:cf.digest(f) for f in sorted(HERE.glob('*.py'))},
        references={f:cf.digest(HERE/f) for f in ('v11_anchor_full_reference.csv','v11_anchor_full_stage_reference.csv')},
        packages={k:importlib.metadata.version(k) for k in PKGS})

def score_id(cfg,data,test,train,n,m):
    return dict(schema='p0-aligned-numeric-v1',condition=cfg['condition'],seed=SEED,test=test,
        scenario=n,model=m,train=train,inputs=cfg['data'],feature_hash=cfg['raw_manifest']['feature_sha256'],
        code={k:cfg['code'][k] for k in ('fusion_p0.py','run_v5.py','run_v7.py','run_v9.py','run_v10.py','run_v11.py','prepare_raw_v11.py')},
        packages=cfg['packages'],tail_sha=p.TAIL_SHA,aligned_row_sha=data[n]['_row_sha'],
        fit_row_sha={k:data[k]['_row_sha'] for k in train},rows=len(data[n]['arr']))

def get_score(root,ident):
    stem=cf.key(ident);f=root/(stem+'.npy');m=root/(stem+'.json')
    if not (f.is_file() and m.is_file()):return None
    try:
        meta=json.loads(m.read_text())
        assert meta['identity']==ident and meta['sha256']==cf.digest(f)
        a=np.load(f,allow_pickle=False)
        assert a.shape==(ident['rows'],) and a.dtype==np.float32 and np.isfinite(a).all() and ((a>=0)&(a<=1)).all()
        os.utime(f,None);return a
    except Exception as e:
        print('Rejected invalid score cache',stem,type(e).__name__,flush=True)
        f.unlink(missing_ok=True);m.unlink(missing_ok=True);return None

def put_score(root,ident,a,max_gb):
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    a=np.asarray(a);assert a.shape==(ident['rows'],) and a.dtype==np.float32 and np.isfinite(a).all()
    cap=int(max_gb*2**30)
    if cap<a.nbytes+4096 or shutil.disk_usage(root).free<3*2**30:return False
    stem=cf.key(ident);f=root/(stem+'.npy')
    others=sorted((x for x in root.glob('*.npy') if x!=f),key=lambda x:x.stat().st_mtime)
    total=sum(x.stat().st_size for x in others)
    for x in others:
        if total+a.nbytes+4096<=cap:break
        total-=x.stat().st_size;x.unlink();x.with_suffix('.json').unlink(missing_ok=True)
    tmp=root/(stem+'.tmp-'+uuid.uuid4().hex)
    try:
        with tmp.open('wb') as handle:np.save(handle,a,allow_pickle=False)
        os.replace(tmp,f);cf.atomic_json(root/(stem+'.json'),dict(identity=ident,sha256=cf.digest(f)))
        return True
    except OSError as e:
        print('Optional cache write failed',str(e),flush=True);return False
    finally:tmp.unlink(missing_ok=True)

def scores(data,test,cfg,cache,max_gb):
    train,val=p.split(data,test);names=val+[test]
    es={n:{} for n in names};ident={};audit=[];tim={'cache_read_s':0.,'cache_write_s':0.,'xgb_fit_and_matrix_s':0.,'event_prediction_s':0.}
    for n in names:
        for m in p.MODELS:
            i=score_id(cfg,data,test,train,n,m);ident[n,m]=i;t=time.perf_counter();a=get_score(cache,i)
            tim['cache_read_s']+=time.perf_counter()-t
            if a is not None:es[n][m]=a
            audit.append(dict(test=test,seed=SEED,scenario=n,model=m,cache_hit=a is not None,rows=i['rows'],
                aligned_row_sha=i['aligned_row_sha'],cache_key=cf.key(i),tail_sha=p.TAIL_SHA,cache_written=False))
    needed={m for m in p.MODELS if any(m not in es[n] for n in names)}
    trainaudit=[]
    if needed:
        print('FIT START',test,'models',sorted(needed),flush=True);t=time.perf_counter()
        models,tc,total,ta=p.fit_selected([data[n] for n in train],needed)
        tim['xgb_fit_and_matrix_s']=time.perf_counter()-t
        trainaudit=[dict(test=test,seed=SEED,scenario=n,models=';'.join(sorted(needed)),**a) for n,a in zip(train,ta)]
        for n in names:
            missing={m:models[m] for m in models if m not in es[n]}
            if not missing:continue
            t=time.perf_counter();pred=p.predict_selected(data[n],missing,tc,total);tim['event_prediction_s']+=time.perf_counter()-t
            for m,a in pred.items():
                es[n][m]=a;t=time.perf_counter();written=put_score(cache,ident[n,m],a,max_gb)
                tim['cache_write_s']+=time.perf_counter()-t
                next(r for r in audit if r['scenario']==n and r['model']==m)['cache_written']=written
    else:print('ALL ALIGNED SCORE CACHE HIT — skip fitting and prediction',test,flush=True)
    assert all(set(es[n])==set(p.MODELS) for n in names)
    return es,audit,trainaudit,tim

def parity(records,reference,keys):
    ref=reference.copy()
    left=pd.DataFrame(records)
    assert not left.duplicated(keys).any() and not ref.duplicated(keys).any()
    j=left.merge(ref,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    assert len(j)==len(left)==len(ref),'incomplete parity reference'
    matches=[]
    for c in ref.columns:
        if c in keys:continue
        a,b=j[c+'_new'],j[c+'_old']
        if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
            ok=np.isclose(pd.to_numeric(a).to_numpy(float),pd.to_numeric(b).to_numpy(float),rtol=1e-9,atol=1e-9,equal_nan=True)
        else:ok=(a.eq(b)|(a.isna()&b.isna())).to_numpy()
        j[c+'_match']=ok;matches.append(c+'_match')
    j['all_match']=j[matches].all(axis=1)
    return j

def validate(res,test,condition,ref,stage_ref):
    rows=pd.DataFrame(res['rows']);d=pd.DataFrame(res['details'])
    assert len(rows)==20 and set(zip(rows.policy,rows.budget))=={(x,b) for x in p.POLICIES for b in p.BUDGETS}
    assert rows.test.eq(test).all() and rows.seed.eq(SEED).all() and d.test.eq(test).all() and d.seed.eq(SEED).all()
    assert not d.duplicated(['test','seed','policy','budget','stage_id']).any()
    assert (rows.validation_worst_fa<=rows.budget+1e-9).all() and (rows.validation_precision>=p.v9.PRECISION-1e-9).all()
    assert (rows.hits+rows.miss_unavailable+rows.miss_bin_deadline+rows.miss_policy==rows.mapped_stages).all()
    q=d.groupby(['policy','budget']).detected.agg(['sum','count']).reset_index().merge(rows,on=['policy','budget'],validate='one_to_one')
    assert len(q)==len(rows) and (q['sum']==q.hits).all() and (q['count']==q.mapped_stages).all()
    for k in ('width','hop','cooldown','available','grid_available','mapped_stages'):
        assert rows.groupby('budget')[k].nunique().eq(1).all()
    assert (rows.pending_started==0).all() and (rows.reassessment_checks==0).all()
    rr=ref[(ref.test==test)&(ref.condition==condition)&(ref.seed==SEED)]
    sr=stage_ref[(stage_ref.test==test)&(stage_ref.condition==condition)&(stage_ref.seed==SEED)]
    a=parity(rows[rows.policy==p.A].assign(condition=condition).to_dict('records'),rr,KEY)
    b=parity(d[d.policy==p.A].assign(condition=condition).to_dict('records'),sr,SK)
    ma=pd.DataFrame(res['matching_audit']);mr=pd.DataFrame(res['matched_rows']);md=pd.DataFrame(res['matched_details'])
    assert len(ma)==len(mc.ALL) and set(ma.comparison)==set(mc.ALL)
    assert len(mr)==int(ma.feasible.sum()) and not mr.comparison.duplicated().any()
    assert set(mr.comparison)==set(ma[ma.feasible].comparison)
    for r in mr.itertuples():
        z=md[md.comparison==r.comparison]
        assert len(z)==r.mapped_stages and int(z.detected.sum())==r.hits and z.stage_id.is_unique
        assert r.validation_worst_fa<=1.+1e-9
        assert pd.isna(r.validation_precision) or r.validation_precision>=p.v9.PRECISION-1e-9
        if r.comparison=='anchor_rate_matched':assert r.validation_fa<=r.target_validation_fa+1e-9
        if r.comparison=='anchor_recall_matched':assert r.validation_recall>=r.target_validation_recall-1e-9
        if r.comparison=='anchor_precision_matched':assert r.validation_precision>=r.target_validation_precision-1e-9
    return a,b

def csv(path,df):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');df.to_csv(tmp,index=False);os.replace(tmp,path)

def commit(res,a,b,local,archive,test):
    stem=f'{SEED}_{test}';lp=local/(stem+'.json')
    for pa,suffix in ((a,'_parity.csv'),(b,'_stage_parity.csv')):
        src=local/(stem+suffix);csv(src,pa);cf.atomic_copy(src,archive/src.name)
    if not (a.all_match.all() and b.all_match.all()):
        raise RuntimeError(f'V11 control parity failed {test}; inspect parity CSV; no result committed')
    cf.atomic_json(lp,res);cf.atomic_copy(lp,archive/lp.name)

def export(local,archive):
    jobs=[json.loads(f.read_text()) for f in sorted(local.glob(f'{SEED}_*.json'))]
    if not jobs:return
    for k,name in TABLES.items():
        df=pd.DataFrame([r for j in jobs for r in j[k]])
        # Cache-only resumed runs may have zero training rows; ensure valid CSV schema.
        if df.empty and k=='training':df=pd.DataFrame(columns=['test','seed','scenario','models','rows','positive','available_positive'])
        path=local/(name+'.csv');csv(path,df);cf.atomic_copy(path,archive/path.name)
    for suf,name in [('_parity.csv','historical_v11_control_parity'),('_stage_parity.csv','historical_v11_stage_parity')]:
        paths=[local/(f'{SEED}_{j["rows"][0]["test"]}'+suf) for j in jobs]
        f=local/(name+'.csv');csv(f,pd.concat([pd.read_csv(x) for x in paths],ignore_index=True));cf.atomic_copy(f,archive/f.name)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--normalized',required=True);ap.add_argument('--raw-features',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--archive',required=True);ap.add_argument('--cache',required=True)
    ap.add_argument('--cache-gb',type=float,default=12);ap.add_argument('--condition',choices=p.CONDITIONS,required=True)
    ap.add_argument('--test-scenario',choices=NAMES)
    ap.add_argument('--seed',type=int,choices=(9102,9103),required=True)
    global SEED
    a=ap.parse_args();SEED=a.seed;root=Path(a.normalized);rd=Path(a.raw_features);local=Path(a.out);archive=Path(a.archive);cache=Path(a.cache)
    assert local.resolve()!=archive.resolve()
    cfg=config(root,rd,a.condition);v7.checkpoint(local,cfg);v7.checkpoint(archive,cfg)
    ref=pd.read_csv(HERE/'v11_anchor_full_reference.csv',dtype={'test':str});sr=pd.read_csv(HERE/'v11_anchor_full_stage_reference.csv',dtype={'test':str,'stage_id':str})
    tests=[a.test_scenario] if a.test_scenario else list(NAMES)
    # Restore and revalidate every previously committed checkpoint; do not redo model fits.
    for n in NAMES:
        f=local/f'{SEED}_{n}.json';g=archive/f.name
        if f.exists() and g.exists():assert cf.digest(f)==cf.digest(g),'Conflicting checkpoints '+n
        if not f.exists() and g.exists():cf.atomic_copy(g,f)
        if f.exists():
            res=json.loads(f.read_text());pa,pb=validate(res,n,a.condition,ref,sr)
            assert pa.all_match.all() and pb.all_match.all()
            if not g.exists():commit(res,pa,pb,local,archive,n)
            else:
                for x,suffix in ((pa,'_parity.csv'),(pb,'_stage_parity.csv')):
                    path=local/(f'{SEED}_{n}'+suffix)
                    if not path.exists():csv(path,x)
            if n in tests:print('CHECKPOINT HIT',a.condition,n,flush=True)
    todo=[n for n in tests if not (local/f'{SEED}_{n}.json').exists()]
    if not todo:export(local,archive);return
    t=time.perf_counter();al=pd.read_parquet(root/'alerts.parquet',columns=['alert_id','scenario','entity','event_time','source','severity','category'])
    lab=pd.read_parquet(root/'labels.parquet',columns=['alert_id','label_status','stage_id'])
    st=pd.read_parquet(root/'stages.parquet');df=al.merge(lab,on='alert_id',validate='one_to_one');del al,lab
    assert sorted(df.scenario.unique())==list(NAMES)
    load_s=time.perf_counter()-t;t=time.perf_counter();data={}
    for j,n in enumerate(NAMES):
        ft=pd.read_parquet(rd/f'raw_features_{n}.parquet')
        data[n]=p.aligned_replay(df[df.scenario==n],st[st.scenario==n],SEED+j*10000,a.condition,ft)
        del ft
    del df,st
    replay_s=time.perf_counter()-t
    for i,n in enumerate(todo):
        t=time.perf_counter();es,ca,ta,tm=scores(data,n,cfg,cache,a.cache_gb)
        res,ts=p.sweep(data,es,n,SEED)
        extra,match_s=mc.evaluate_matched(data,es,n,SEED,res);res.update(extra);ts['matched_evaluation_s']=match_s;del es
        res.update(cache=ca,training=ta)
        tick=time.perf_counter();pa,pb=validate(res,n,a.condition,ref,sr)
        tm.update(ts,control_check_s=time.perf_counter()-tick,prepare_load_s=load_s if i==0 else 0.,
                  replay_s=replay_s if i==0 else 0.)
        res['timing']=[dict(test=n,seed=SEED,cache_hits=sum(r['cache_hit'] for r in ca),cache_total=len(ca),
                            fold_seconds=time.perf_counter()-t,**tm)]
        tick=time.perf_counter();commit(res,pa,pb,local,archive,n)
        # separate sync record; immutable result checksum is not modified after commit
        profile=dict(archive_sync_s=time.perf_counter()-tick,**res['timing'][0])
        cf.atomic_json(local/(f'profile_{SEED}_{n}.json'),profile);cf.atomic_copy(local/(f'profile_{SEED}_{n}.json'),archive/(f'profile_{SEED}_{n}.json'))
        print('COMPLETED',a.condition,n,'parity',int(pa.all_match.sum()),'/',len(pa),'stages',int(pb.all_match.sum()),'/',len(pb),
              'seconds',round(time.perf_counter()-t,1),flush=True)
    export(local,archive)
if __name__=='__main__':main()
