"""V5: causal event classification + temporal fusion, exploratory AIT-ADS.
No attack names, stage IDs, labels, scenario or host identities are model features.
One emission per nonoverlapping arrival-time bin; previous context is feature-only.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

SOURCES=['wazuh','suricata','aminer']
BUDGETS=(.1,.387,.5,1.)
WIDTHS=(30,120,300,900)
SEEDS=(9101,9102,9103)
FAMILIES=('count_source','event_only','temporal_only','fusion','fusion_robust','fusion_900')
CONDITIONS=('independent','correlated','outage')

def replay(df, stages, seed, condition):
    # Same masks as V3 for identical input ordering, random stream and disruption settings.
    df=df.sort_values(['event_time','alert_id']).copy(); rng=np.random.default_rng(seed)
    event=df.event_time.to_numpy(float); src=pd.Categorical(df.source,categories=SOURCES).codes
    if (src<0).any(): raise ValueError('Unexpected source')
    keep=rng.random(len(df))>=.1; delay=rng.exponential(900*np.array([.5,1,2])[src])
    if condition=='correlated':
        _,bins=np.unique(np.floor((event-event.min())/600),return_inverse=True)
        delay*=np.where(rng.random(bins.max()+1)<.1,4.,2/3)[bins]
    elif condition=='outage':
        start=rng.uniform(event.min(),max(event.min(),event.max()-1800)); chosen=rng.integers(0,3)
        keep &= ~((src==chosen)&(event>=start)&(event<start+1800))
    df['arrival']=np.ceil(event+delay).astype('int64'); df['src']=src
    h=float((event.max()-event.min())/3600); assert h>0
    df=df.loc[keep].sort_values(['entity','arrival','alert_id']).reset_index(drop=True)
    a=df.arrival.to_numpy(); src=df.src.to_numpy(); sev=df.severity.fillna(-1).to_numpy(np.float32)
    token=(df.source.astype(str)+'|'+df.category.fillna('<missing>').astype(str)).to_numpy().reshape(-1,1)
    source=df.source.to_numpy().reshape(-1,1)
    cats=np.concatenate([source,token],axis=1)
    basic=np.column_stack([sev,sev<0]).astype('float32')
    # Arrival-order causal features. All arrivals at a given second are visible together.
    # No historical label, stage, absolute time, or host ID is used in any feature.
    context=np.zeros((len(df),12),np.float32)
    for idx in df.groupby('entity',sort=False,dropna=False).indices.values():
        t=a[idx]; ss=src[idx]; v=sev[idx]; right=np.searchsorted(t,t,'right')
        c=0
        for window in (60,300,900):
            left=np.searchsorted(t,t-window,'right')
            for j in range(3):
                prefix=np.r_[0,np.cumsum(ss==j)]; context[idx,c]=np.log1p(prefix[right]-prefix[left]); c+=1
            prefix=np.r_[0,np.cumsum(v>=.7)]; context[idx,c]=np.log1p(prefix[right]-prefix[left]); c+=1
    y=df.label_status.eq('known_positive').to_numpy(); unknown=df.label_status.eq('unknown').to_numpy()
    first=stages.set_index('stage_id').first_positive_time.dropna().to_dict(); keys=sorted(first); idx={s:i for i,s in enumerate(keys)}
    stage=np.array([idx.get(s,-1) if pos else -1 for s,pos in zip(df.stage_id,y)],dtype='int32')
    start=np.array([first[k] for k in keys]); valid=stage>=0
    physical=set(stage[valid & (a<=start[np.maximum(stage,0)]+900)]) if len(start) else set()
    return dict(arr=a,entity=df.entity.fillna('<missing>').to_numpy(),src=src,cats=cats,basic=basic,context=context,y=y,unknown=unknown,stage=stage,first=start,physical=physical,hours=h,all_stages=len(stages))

def fit_models(train):
    # Uniform reproducible subsampling within each scenario; equal scenario total weights.
    # Unknown is a nonpositive proxy (not a confirmed benign event).
    rng=np.random.default_rng(721); blocks=[]; ww=[]
    for d in train:
        ix=rng.choice(len(d['y']),min(60000,len(d['y'])),replace=False); blocks.append((d,ix)); ww.append(np.full(len(ix),1/max(1,len(ix))))
    cats=np.concatenate([d['cats'][ix] for d,ix in blocks]); basic=np.concatenate([d['basic'][ix] for d,ix in blocks]); context=np.concatenate([d['context'][ix] for d,ix in blocks]); y=np.concatenate([d['y'][ix] for d,ix in blocks]); w=np.concatenate(ww); w*=len(w)/w.sum()
    if np.unique(y).size!=2: raise ValueError('Need both proxy classes in training')
    enc=OneHotEncoder(handle_unknown='ignore',min_frequency=3,dtype=np.float32).fit(cats)
    cat=enc.transform(cats); x=hstack([cat,csr_matrix(basic)],format='csr'); z=hstack([x,csr_matrix(context)],format='csr')
    # Same estimator and training rows for the two models; temporal model adds 12 causal features.
    def model(X): return XGBClassifier(n_estimators=100,max_depth=5,learning_rate=.12,subsample=.85,colsample_bytree=.9,reg_lambda=5,tree_method='hist',n_jobs=2,random_state=721,eval_metric='logloss').fit(X,y,sample_weight=w)
    return enc,model(x),model(z)

def predict(d,models):
    enc,event,temporal=models; P=[]; Q=[]
    for i in range(0,len(d['y']),100000):
        s=slice(i,i+100000); x=hstack([enc.transform(d['cats'][s]),csr_matrix(d['basic'][s])],format='csr'); z=hstack([x,csr_matrix(d['context'][s])],format='csr')
        P.append(event.predict_proba(x)[:,1]); Q.append(temporal.predict_proba(z)[:,1])
    return np.concatenate(P),np.concatenate(Q)

def make_bins(d,p,q,width):
    # Each row belongs to exactly one host/time bin. End boundary is a causal decision point.
    # An event exactly at a boundary belongs to the next bin, never to an earlier decision.
    a=d['arr']; b=a//width; change=np.r_[True,(b[1:]!=b[:-1])|(d['entity'][1:]!=d['entity'][:-1])]; starts=np.flatnonzero(change); ids=np.cumsum(change)-1
    end=(b[starts]+1)*width; n=len(starts); cnt=np.diff(np.r_[starts,len(a)])
    source_counts=np.column_stack([np.add.reduceat(d['src']==s,starts) for s in range(3)])
    div=(source_counts>0).sum(1); pos=np.logical_or.reduceat(d['y'],starts); unk=np.logical_or.reduceat(d['unknown'],starts)
    event=np.maximum.reduceat(p,starts); temporal=np.maximum.reduceat(q,starts)
    # Event-wise fusion before max pooling; score variants selected on validation only.
    avg=np.maximum.reduceat((p+q)/2,starts); maximum=np.maximum(event,temporal)
    # count/source rule ranked by count, with minimum-source restriction applied later.
    st=d['stage']; ix=np.flatnonzero(st>=0); pair=pd.DataFrame({'bin':ids[ix],'stage':st[ix]}).drop_duplicates()
    if len(pair):
        lat=end[pair['bin'].to_numpy()]-d['first'][pair['stage'].to_numpy()]; ok=(lat>=0)&(lat<=900); pair=pair.loc[ok]; lat=lat[ok]
    else: lat=np.array([],dtype=int)
    e=pair['bin'].to_numpy(dtype=int); s=pair['stage'].to_numpy(dtype=int)
    return dict(cnt=cnt,div=div,pos=pos,unk=unk,event=event,temporal=temporal,avg=avg,max=maximum,e=e,s=s,lat=lat,physical=d['physical'],grid=set(s),mapped=len(d['first']),all_stages=d['all_stages'],hours=d['hours'])

def score(b,kind,minsrc):
    val=b['cnt'].astype(float) if kind=='count' else b[kind].astype(float)
    return np.where(b['div']>=minsrc,val,-np.inf)

def calibrate(bs,ss,budget,robust=False):
    # Exact order-statistic threshold on validation negatives; strict > prevents budget violation on ties.
    def threshold(bs,ss):
        neg=np.concatenate([s[~b['pos'] & np.isfinite(s)] for b,s in zip(bs,ss)])
        cap=int(math.floor(sum(b['hours'] for b in bs)*budget+1e-9))
        return float(np.partition(neg,len(neg)-cap-1)[len(neg)-cap-1]) if len(neg)>cap else -1e30
    return max(threshold([b],[s]) for b,s in zip(bs,ss)) if robust else threshold(bs,ss)

def metrics(b,s,thr):
    emit=s>thr; hit=np.full(b['mapped'],np.inf); ok=emit[b['e']]; np.minimum.at(hit,b['s'][ok],b['lat'][ok]); detected=np.isfinite(hit); fa=emit&~b['pos']; n=int(emit.sum()); f=int(fa.sum()); available=len(b['physical']); grid=len(b['grid']); hits=int(detected.sum()); assert hits<=grid<=available<=b['mapped']
    return dict(hits=hits,hits_5m=int((hit<=300).sum()),mapped_stages=b['mapped'],all_stages=b['all_stages'],available=available,grid_available=grid,miss_unavailable=b['mapped']-available,miss_bin_deadline=available-grid,miss_policy=grid-hits,false_alerts=f,strict_false_alerts=int((fa&~b['unk']).sum()),emitted=n,hours=b['hours'],fa_per_h=f/b['hours'],recall=hits/max(1,b['mapped']),evidence_precision=(n-f)/n if n else None,median_latency_s=float(np.median(hit[detected])) if hits else None)

def pool(ms):
    return sum(m['hits'] for m in ms)/max(1,sum(m['mapped_stages'] for m in ms)),sum(m['false_alerts'] for m in ms)/sum(m['hours'] for m in ms)

def fold(data,test,seed):
    names=sorted(data); i=names.index(test); val=[names[(i+j)%len(names)] for j in (1,2)]; train=[n for n in names if n not in val+[test]]
    models=fit_models([data[n] for n in train]); P={n:predict(data[n],models) for n in val+[test]}; bins={n:{w:make_bins(data[n],*P[n],w) for w in WIDTHS} for n in val+[test]}
    families={'count_source':('count',),'event_only':('event',),'temporal_only':('temporal',),'fusion':('avg','max'),'fusion_robust':('avg','max'),'fusion_900':('avg','max')}; rows=[]
    for family,kinds in families.items():
        for budget in BUDGETS:
            options=[]
            for w in ((900,) if family=='fusion_900' else WIDTHS):
                bs=[bins[n][w] for n in val]
                for kind in kinds:
                    for minsrc in (1,2,3):
                        ss=[score(b,kind,minsrc) for b in bs]; thr=calibrate(bs,ss,budget,family=='fusion_robust'); ms=[metrics(b,s,thr) for b,s in zip(bs,ss)]; r,f=pool(ms); worst=max(m['fa_per_h'] for m in ms)
                        assert f<=budget+1e-9 and (family!='fusion_robust' or worst<=budget+1e-9)
                        options.append(((-r,f,w,kind,minsrc),w,kind,minsrc,thr,r,f,worst))
            # Never emit always feasible; if no validation hits, prefer never-alert to an arbitrary rule.
            options.append(((0,0,0,'never',0),30,'event',1,1e30,0.,0.,0.))
            _,w,kind,minsrc,thr,vr,vf,vworst=min(options,key=lambda x:x[0]); z=bins[test][w]; m=metrics(z,score(z,kind,minsrc),thr)
            rows.append(dict(test=test,seed=seed,train=';'.join(train),validation=';'.join(val),policy=family,budget=budget,width=w,score_kind=kind,min_sources=minsrc,threshold=thr,validation_recall=vr,validation_fa=vf,validation_worst_fa=vworst,test_feasible=bool(m['fa_per_h']<=budget+1e-9),**m))
    # Event-level discrimination on known labels only; no threshold selection on test.
    z=data[test]; known=~z['unknown']; diag=[]
    for kind,p in zip(('event','temporal'),P[test]):
        yy=z['y'][known]; pp=p[known]; both=np.unique(yy).size==2
        diag.append(dict(test=test,seed=seed,model=kind,n=len(yy),positives=int(yy.sum()),auroc=float(roc_auc_score(yy,pp)) if both else None,auprc=float(average_precision_score(yy,pp)) if both else None))
    return rows,diag

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--normalized',required=True);ap.add_argument('--out',required=True);ap.add_argument('--condition',choices=CONDITIONS,required=True);ap.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));ap.add_argument('--test-scenario'); args=ap.parse_args();root=Path(args.normalized);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    conf=dict(version='v5.0',condition=args.condition,seeds=args.seeds,test_scenario=args.test_scenario,budgets=list(BUDGETS),widths=list(WIDTHS),input_sha256={n:hashlib.file_digest(open(root/n,'rb'),'sha256').hexdigest() for n in ['alerts.parquet','labels.parquet','stages.parquet']},code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()); cfg=out/'config.json'
    if cfg.exists(): assert json.loads(cfg.read_text())==conf,'Configuration changed: use new output directory'
    else: cfg.write_text(json.dumps(conf,indent=2))
    a=pd.read_parquet(root/'alerts.parquet',columns=['alert_id','scenario','entity','event_time','source','severity','category']);l=pd.read_parquet(root/'labels.parquet',columns=['alert_id','label_status','stage_id']);s=pd.read_parquet(root/'stages.parquet');df=a.merge(l,on='alert_id',validate='one_to_one');del a,l;names=sorted(df.scenario.unique());assert len(names)==8
    for seed in args.seeds:
        todo=[n for n in ([args.test_scenario] if args.test_scenario else names) if not (out/f'{seed}_{n}.json').exists()]
        if not todo: continue
        data={n:replay(df[df.scenario==n],s[s.scenario==n],seed+j*10000,args.condition) for j,n in enumerate(names)}
        for test in todo:
            rows,diag=fold(data,test,seed); path=out/f'{seed}_{test}.json'; tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(rows=rows,diagnostics=diag),allow_nan=False));tmp.replace(path);print(args.condition,seed,test,'completed',flush=True)
    jobs=[json.loads(p.read_text()) for p in sorted(out.glob('[0-9]*_*.json'))];pd.DataFrame([r for j in jobs for r in j['rows']]).to_csv(out/'stage_results.csv',index=False);pd.DataFrame([r for j in jobs for r in j['diagnostics']]).to_csv(out/'event_diagnostics.csv',index=False)
if __name__=='__main__': main()
