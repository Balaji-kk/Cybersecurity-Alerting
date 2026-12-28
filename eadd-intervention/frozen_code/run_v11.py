"""EDAR V11: matched raw payload feature enrichment on the original AIT-ADS replay.
Data identity and exact provenance joins are verified separately; event identifiers
are used only for alignment. No labels, host/scenario IDs, raw positions or text
strings enter the model. Offline signature/rank audits never feed calibration.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score,average_precision_score
from xgboost import XGBClassifier
import run_v5 as v5
import run_v7 as v7
import run_v9 as v9
import run_v10 as v10
import prepare_raw_v11 as raw

VERSION='v11.0'
FAMILIES=('sparse_unbalanced','sparse_stage_balanced','raw_structured_unbalanced',
          'raw_structured_stage_balanced','raw_semantic_unbalanced','raw_semantic_stage_balanced')
PRIMARY='raw_semantic_stage_balanced'
GRIDS=v9.GRIDS;BUDGETS=v9.BUDGETS;SEEDS=v9.SEEDS;CONDITIONS=v9.CONDITIONS
REPRS=('normalized_signature','structured_signature','semantic_signature')
# Only explicitly named allowlisted fields; IDs and label metadata cannot enter.
def signature_arrays(d):
    base=pd.DataFrame({'token':d['cats'][:,1],'severity':d['basic'][:,0]})
    # Categorical fields and coarse protocol/status features, not the entire vector.
    # The richer signature is nested (includes all the normalized signature fields).
    more=pd.DataFrame(d['raw_cats'],columns=raw.RAW_CAT)
    coarse=pd.DataFrame(d['raw_num'][:,[raw.RAW_NUM.index(k) for k in ('src_port_bucket','dst_port_bucket','http_status_class')]],
                        columns=['src_port_bucket','dst_port_bucket','http_status_class'])
    core=pd.concat([base,more,coarse],axis=1)
    # Generic binary message flags only (exclude the high-cardinality message lengths).
    bits=pd.DataFrame(d['raw_text'][:,4:].astype(np.int8),columns=list(raw.LEXICON))
    return [pd.util.hash_pandas_object(x,index=False).to_numpy(np.uint64) for x in (base,core,pd.concat([core,bits],axis=1))]

def signature_stats(s,d):
    g=pd.DataFrame({'signature':s,'label':np.where(d['unknown'],2,d['y'].astype(np.int8))})
    t=g.groupby(['signature','label'],sort=False).size().unstack(fill_value=0).reindex(columns=[0,1,2],fill_value=0)
    t.columns=['negative','positive','unknown'];return t

def replay_payload(df,stages,seed,condition,features):
    # Reconstruct the exact unchanged V5 ordering and align payloads on alert_id.
    d=v5.replay(df,stages,seed,condition)
    f=df.sort_values(['event_time','alert_id']).copy()
    event=f.event_time.to_numpy(float);src=pd.Categorical(f.source,categories=v5.SOURCES).codes
    rng=np.random.default_rng(seed);keep=rng.random(len(f))>=.1
    delay=rng.exponential(900*np.array([.5,1,2])[src])
    if condition=='correlated':
        _,bins=np.unique(np.floor((event-event.min())/600),return_inverse=True)
        delay*=np.where(rng.random(bins.max()+1)<.1,4.,2/3)[bins]
    elif condition=='outage':
        start=rng.uniform(event.min(),max(event.min(),event.max()-1800));chosen=rng.integers(0,3)
        keep &= ~((src==chosen)&(event>=start)&(event<start+1800))
    f['arrival']=np.ceil(event+delay).astype('int64')
    f=f.loc[keep].sort_values(['entity','arrival','alert_id'])
    assert np.array_equal(f.arrival.to_numpy(),d['arr'])
    assert np.array_equal(f.entity.fillna('<missing>').to_numpy(),d['entity'])
    assert np.array_equal(f.label_status.eq('known_positive').to_numpy(),d['y'])
    assert np.array_equal(f.source.to_numpy(),d['cats'][:,0])
    feat=features.set_index('alert_id',verify_integrity=True)
    if set(feat.columns)!=set(raw.ALL_FEATURES) or len(feat)!=len(df) or not df.alert_id.isin(feat.index).all():
        raise ValueError('Raw feature schema or coverage mismatch')
    aligned=feat.loc[f.alert_id]
    d['raw_cats']=aligned[list(raw.RAW_CAT)].to_numpy(dtype=object)
    d['raw_num']=aligned[list(raw.RAW_NUM)].to_numpy(dtype=np.float32)
    d['raw_text']=aligned[list(raw.TEXT_NUM)].to_numpy(dtype=np.float32)
    assert not np.isinf(d['raw_num']).any() and not np.isinf(d['raw_text']).any()
    d['signatures']=signature_arrays(d)
    d['sig_stats']=[signature_stats(s,d) for s in d['signatures']]
    d['stage_keys']=sorted(stages.set_index('stage_id').first_positive_time.dropna().index)
    return d

def fit_enriched(train):
    # Identical rows, weights, base design and tree hyperparameters to V9.
    rng=np.random.default_rng(9331)
    tc=[v7.token_counts(d) for d in train];total=sum(len(d['y']) for d in train)
    allc=pd.concat(tc).groupby(level=0).sum();blocks=[];audit=[]
    for i,d in enumerate(train):
        ix,raw_w=v7.samples(d,rng)
        if not len(ix):continue
        other=allc.subtract(tc[i],fill_value=0).clip(lower=0)
        base=np.column_stack([d['basic'][ix],v7.rarity(d,other,total-len(d['y']),ix),v7.enrich(d)[ix]])
        structured=np.column_stack([base,d['raw_num'][ix]])
        cats=np.column_stack([d['cats'][ix],d['raw_cats'][ix]])
        y=d['y'][ix];w0=v9.weights(d,ix,raw_w,False);w1=v9.weights(d,ix,raw_w,True)
        assert y.sum()==d['y'].sum() and not d['unknown'][ix].any()
        blocks.append((cats,structured,d['raw_text'][ix],y,w0,w1))
        audit.append(dict(rows=len(ix),positive=int(y.sum()),available_positive=int(d['y'].sum())))
    cats,structured,txt,y,w0,w1=[np.concatenate([b[j] for b in blocks]) for j in range(6)]
    del blocks
    enc=OneHotEncoder(handle_unknown='ignore',min_frequency=3,dtype=np.float32).fit(cats)
    X=hstack([enc.transform(cats),csr_matrix(structured)],format='csr');del cats,structured
    def fit(A,w):
        return XGBClassifier(n_estimators=250,max_depth=5,learning_rate=.05,max_delta_step=1,
                             subsample=.85,colsample_bytree=.9,reg_lambda=5,tree_method='hist',
                             n_jobs=2,random_state=9331,eval_metric='logloss').fit(A,y,sample_weight=w*len(w)/w.sum())
    a=fit(X,w0);b=fit(X,w1)
    Z=hstack([X,csr_matrix(txt)],format='csr');del X,txt
    c=fit(Z,w0);d=fit(Z,w1)
    return enc,a,b,c,d,allc,total,audit

def predict_enriched(d,m):
    enc,a,b,c,e,tc,total,_=m;z=v7.enrich(d);outs=[[],[],[],[]]
    for i in range(0,len(d['y']),100000):
        sl=slice(i,i+100000)
        structured=np.column_stack([d['basic'][sl],v7.rarity(d,tc,total,sl),z[sl],d['raw_num'][sl]])
        cats=np.column_stack([d['cats'][sl],d['raw_cats'][sl]])
        X=hstack([enc.transform(cats),csr_matrix(structured)],format='csr')
        outs[0].append(a.predict_proba(X)[:,1]);outs[1].append(b.predict_proba(X)[:,1])
        Z=hstack([X,csr_matrix(d['raw_text'][sl])],format='csr')
        outs[2].append(c.predict_proba(Z)[:,1]);outs[3].append(e.predict_proba(Z)[:,1])
    return tuple(np.concatenate(x) for x in outs)

def bins(d,scores,width,hop):
    # V9 timer geometry, same sparse maxima. V10 implementation is verified
    # against all real V9 controls; the only difference is the score list.
    a=d['arr'];entity=d['entity'];edges=np.r_[0,np.flatnonzero(entity[1:]!=entity[:-1])+1,len(a)]
    ls=[];rs=[];ts=[];hs=[];new=[]
    for h,(l,r) in enumerate(zip(edges[:-1],edges[1:])):
        t=a[l:r]
        if not len(t):continue
        occupied=(np.unique(t//hop)+1)*hop
        end=np.unique(np.concatenate([occupied+o for o in range(0,v9.WAIT+1,hop)]))
        rr=np.searchsorted(t,end,'left')+l;ll=np.searchsorted(t,end-width,'left')+l
        ok=rr>ll;ls.append(ll[ok]);rs.append(rr[ok]);ts.append(end[ok]);hs.append(np.full(ok.sum(),h,np.int32));new.append(np.isin(end[ok],occupied))
    left,right,time,host,fresh=map(np.concatenate,(ls,rs,ts,hs,new))
    raw_ix=np.flatnonzero(d['stage']>=0)
    b=dict(d=d,left=left,right=right,time=time,host=host,fresh=fresh,
           raw_scores=np.column_stack([v10.rolling_max(left,right,scores[fam]) for fam in FAMILIES]),
           pos=np.r_[0,np.cumsum(d['y'],dtype=np.int64)],unk=np.r_[0,np.cumsum(d['unknown'],dtype=np.int64)],
           raw=raw_ix,sid=d['stage'][raw_ix])
    b['grid']=v7.credited(b,np.arange(len(time)),dedup=False)[0];return b

def fit_rank(bs):
    refs=[]
    for j in range(len(FAMILIES)):
        arrays=[]
        for b in bs:
            neg=b['fresh']&(b['pos'][b['right']]==b['pos'][b['left']]);x=np.sort(b['raw_scores'][neg,j])
            if len(x):arrays.append(x)
        if not arrays:raise ValueError('No validation nonpositive windows')
        refs.append(arrays)
    return refs

def transform(b,refs):
    return {fam:-np.log10(v10.tail_fraction(b['raw_scores'][:,j],refs[j])) for j,fam in enumerate(FAMILIES)}

def diagnostic(data,train,val,test,scores):
    d=data[test];fitstats=[pd.concat([data[n]['sig_stats'][j] for n in train]).groupby(level=0,sort=False).sum() for j in range(len(REPRS))]
    tscores=scores[test];neg=~d['y']
    neg_refs={fam:np.sort(tscores[fam][neg]) for fam in FAMILIES}
    val_refs={fam:[np.sort(scores[n][fam][~data[n]['y']]) for n in val if (~data[n]['y']).any()] for fam in FAMILIES}
    overlap=[];rank=[]
    for k,key in enumerate(d['stage_keys']):
        ix=np.flatnonzero((d['stage']==k)&(d['arr']>=d['first'][k])&(d['arr']<=d['first'][k]+900));n=len(ix)
        bfit=btest=np.zeros(n,bool)
        for j,rep in enumerate(REPRS):
            s=d['signatures'][j][ix]
            fa=fitstats[j].reindex(s,fill_value=0).to_numpy();ta=d['sig_stats'][j].reindex(s,fill_value=0).to_numpy()
            trainneg=fa[:,0]>0;testneg=ta[:,0]>0
            if j==0:bfit=trainneg;btest=testneg
            overlap.append(dict(stage_id=str(key),representation=rep,arrived_events=n,
                                fit_seen_events=int(fa.any(1).sum()),fit_positive_events=int((fa[:,1]>0).sum()),
                                fit_negative_events=int(trainneg.sum()),fit_unknown_events=int((fa[:,2]>0).sum()),
                                test_negative_events=int(testneg.sum()),test_unknown_events=int((ta[:,2]>0).sum()),
                                fit_base_collision_resolved_events=int((bfit&~trainneg).sum()),
                                test_base_collision_resolved_events=int((btest&~testneg).sum())))
        for fam in FAMILIES:
            if n:
                best=float(tscores[fam][ix].max());med=float(np.median(tscores[fam][ix]))
                vf=float(v10.tail_fraction(best,val_refs[fam])) if val_refs[fam] else None
                tf=float(v10.tail_fraction(best,[neg_refs[fam]])) if len(neg_refs[fam]) else None
            else:best=med=vf=tf=None
            rank.append(dict(stage_id=str(key),model=fam,arrived_events=n,max_event_score=best,median_event_score=med,
                             validation_nonpositive_tail=vf,test_nonpositive_tail=tf))
    return overlap,rank

def fold(data,test,seed):
    names=sorted(data);i=names.index(test);val=[names[(i+j)%len(names)] for j in (1,2,3)];train=[n for n in names if n not in val+[test]]
    legacy=v9.fit_pair([data[n] for n in train]);enriched=fit_enriched([data[n] for n in train])
    scores={};sets={};ranks={};diags=[]
    for n in val+[test]:
        u,z=v9.predict_pair(data[n],legacy);a,b,c,e=predict_enriched(data[n],enriched)
        scores[n]=dict(zip(FAMILIES,(u,z,a,b,c,e)));sets[n]={g:bins(data[n],scores[n],*g) for g in GRIDS};ranks[n]={}
        if n==test:
            known=~data[n]['unknown'];y=data[n]['y'][known]
            for fam,sc in scores[n].items():
                both=np.unique(y).size==2
                diags.append(dict(model=fam,n=int(known.sum()),positives=int(y.sum()),
                                  auroc=float(roc_auc_score(y,sc[known])) if both else None,
                                  auprc=float(average_precision_score(y,sc[known])) if both else None))
    for g in GRIDS:
        refs=fit_rank([sets[n][g] for n in val])
        for n in val+[test]:ranks[n][g]=transform(sets[n][g],refs)
    overlap,rank=diagnostic(data,train,val,test,scores)
    rows=[];details=[];cache={}
    for fam in FAMILIES:
        for budget in BUDGETS:
            cfg=v9.select(sets,ranks,val,fam,budget,cache);g=(cfg['width'],cfg['hop']);b=sets[test][g];s=ranks[test][g][fam]
            m,ix=v9.evaluate(b,s,cfg['threshold'],cfg['cooldown'],0)
            assert cfg['validation_worst_fa']<=budget+1e-9 and cfg['validation_precision']>=v9.PRECISION-1e-9
            dd=v9.detail(b,s,ix,cfg['threshold'],0,data[test]['stage_keys'])
            assert sum(x['detected'] for x in dd)==m['hits']
            details.extend(dict(policy=fam,budget=budget,**x) for x in dd)
            rows.append(dict(train=';'.join(train),validation=';'.join(val),policy=fam,budget=budget,
                             test_feasible=bool(m['fa_per_h']<=budget+1e-9),score_kind=fam,**cfg,**m))
    audit=[dict(fitting_scenario=n,outer_train=';'.join(train),outer_validation=';'.join(val),**a) for n,a in zip(train,enriched[-1])]
    def prefix(x):return [dict(test=test,seed=seed,**r) for r in x]
    return {k:prefix(x) for k,x in [('rows',rows),('details',details),('diagnostics',diags),('audit',audit),
                                    ('overlap',overlap),('rank',rank)]}

def config(root,raw_dir,condition,seeds,test):
    c=v9.configuration(root,condition,seeds,test)
    c.update(version=VERSION,families=list(FAMILIES),primary=PRIMARY,raw_manifest=json.loads((raw_dir/'manifest.json').read_text()))
    for f in ('run_v10.py','prepare_raw_v11.py','run_v11.py'):
        c['code_sha256'][f]=raw.digest(Path(__file__).parent/f)
    assert c['raw_manifest']['alerts_sha256']==c['input_sha256']['alerts.parquet']
    for n,h in c['raw_manifest']['feature_sha256'].items():
        if raw.digest(raw_dir/f'raw_features_{n}.parquet')!=h:raise ValueError('Raw feature checksum mismatch')
    return c

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--normalized',required=True);ap.add_argument('--raw-features',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--condition',required=True,choices=CONDITIONS);ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--test-scenario')
    args=ap.parse_args();root=Path(args.normalized);raw_dir=Path(args.raw_features);out=Path(args.out)
    v7.checkpoint(out,config(root,raw_dir,args.condition,args.seeds,args.test_scenario))
    alerts=pd.read_parquet(root/'alerts.parquet',columns=['alert_id','scenario','entity','event_time','source','severity','category'])
    labels=pd.read_parquet(root/'labels.parquet',columns=['alert_id','label_status','stage_id'])
    stages=pd.read_parquet(root/'stages.parquet');df=alerts.merge(labels,on='alert_id',validate='one_to_one');del alerts,labels
    names=sorted(df.scenario.unique());assert len(names)==8
    test_names=[args.test_scenario] if args.test_scenario else names;assert set(test_names)<=set(names)
    for seed in args.seeds:
        todo=[n for n in test_names if not (out/f'{seed}_{n}.json').exists()]
        if not todo:continue
        data={}
        for j,n in enumerate(names):
            ft=pd.read_parquet(raw_dir/f'raw_features_{n}.parquet')
            data[n]=replay_payload(df[df.scenario==n],stages[stages.scenario==n],seed+j*10000,args.condition,ft);del ft
        for test in todo:
            result=fold(data,test,seed);path=out/f'{seed}_{test}.json';tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(path)
            print(args.condition,seed,test,'completed',flush=True)
    jobs=[json.loads((out/f'{s}_{n}.json').read_text()) for s in args.seeds for n in test_names]
    for k,n in [('rows','stage_results'),('details','stage_details'),('diagnostics','event_diagnostics'),('audit','training_audit'),
                ('overlap','signature_overlap_audit'),('rank','stage_rank_audit')]:
        pd.DataFrame([r for j in jobs for r in j[k]]).to_csv(out/(n+'.csv'),index=False)
if __name__=='__main__':main()
