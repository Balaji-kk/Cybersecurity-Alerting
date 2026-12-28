"""EDAR V7: rolling evidence aggregation and scenario-robust calibration.
Exploratory: all AIT-ADS scenarios previously examined. No test labels used for fitting,
selection, or emissions. Offline attribution credits only new mapped evidence since
previous emitted alert, within lookback. Same attribution for all rolling controls.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import csr_matrix,hstack
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score,average_precision_score
from xgboost import XGBClassifier
import run_v5 as v5
BUDGETS=v5.BUDGETS; SEEDS=v5.SEEDS; CONDITIONS=v5.CONDITIONS
FAMILIES=('count_fixed','v5_event_fixed','rolling_max_legacy','rolling_pool_legacy','rolling_max_enriched','rolling_temporal_enriched','rolling_pool_enriched')
PRIMARY='rolling_pool_enriched'
# Fixed before benchmark; pooling ablations use the same widths, hop and cooldown search.
GRIDS=((300,30),(900,60),(300,0)) # hop=0: each arrival second
COOLDOWNS=(60,300)

def enrich(d):
    a=d['arr']; sev=d['basic'][:,0]; old=d['context']; counts=np.expm1(old[:,[0,1,2,4,5,6,8,9,10]]).reshape(-1,3,3)
    feats=[old]
    for j in range(3):
        h=(counts[:,j,:]>.5).astype(np.float32)
        feats.append(np.column_stack([h.sum(1),h[:,0]*h[:,1],h[:,0]*h[:,2],h[:,1]*h[:,2]]))
    rate=(counts[:,0,:].sum(1)/60)/(counts[:,2,:].sum(1)/900+1e-6)
    gap=np.zeros(len(a),np.float32)
    host=d['entity']; edges=np.r_[0,np.flatnonzero(host[1:]!=host[:-1])+1,len(a)]
    for l,r in zip(edges[:-1],edges[1:]):
        t=a[l:r]; hi=t[sev[l:r]>=.7]; i=np.searchsorted(hi,t,side='left')-1
        g=np.full(len(t),3600.,dtype=np.float32); ok=i>=0; g[ok]=np.minimum(3600,t[ok]-hi[i[ok]]); gap[l:r]=np.log1p(g)
    feats.append(np.column_stack([np.log1p(rate),gap])); return np.column_stack(feats).astype(np.float32)

def samples(d,rng,ratio=20):
    pos=np.flatnonzero(d['y']); neg=np.flatnonzero(~d['y']&~d['unknown']); cap=min(len(neg),max(1000,ratio*len(pos)),120000)
    sel=rng.choice(neg,cap,replace=False) if cap else np.array([],dtype=int)
    ix=np.r_[pos,sel]; w=np.r_[np.ones(len(pos)),np.full(cap,len(neg)/max(cap,1))]
    if len(ix): w/=w.sum()
    return ix,w

def token_counts(d): return pd.Series(d['cats'][:,1]).value_counts()
def rarity(d,counts,total,ix=slice(None)):
    n=pd.Series(d['cats'][ix,1]).map(counts).fillna(0).to_numpy(float)
    return np.log((total+1)/(n+1)).astype(np.float32).reshape(-1,1)

def fit_enriched(train):
    rng=np.random.default_rng(721); tc=[token_counts(d) for d in train]; total=sum(len(d['y']) for d in train)
    allc=pd.concat(tc).groupby(level=0).sum(); blocks=[]
    for i,d in enumerate(train):
        ix,w=samples(d,rng)
        if not len(ix): continue
        other=allc.subtract(tc[i],fill_value=0).clip(lower=0)
        b=np.column_stack([d['basic'][ix],rarity(d,other,total-len(d['y']),ix)])
        blocks.append((d['cats'][ix],b,enrich(d)[ix],d['y'][ix],w))
    cat,b,z,y,w=[np.concatenate([t[j] for t in blocks]) for j in range(5)]
    if np.unique(y).size!=2: raise ValueError('Need both confirmed classes')
    w*=len(w)/w.sum(); enc=OneHotEncoder(handle_unknown='ignore',min_frequency=3,dtype=np.float32).fit(cat)
    X=hstack([enc.transform(cat),csr_matrix(b)],format='csr'); Z=hstack([X,csr_matrix(z)],format='csr')
    def model(A): return XGBClassifier(n_estimators=250,max_depth=5,learning_rate=.05,max_delta_step=1,subsample=.85,colsample_bytree=.9,reg_lambda=5,tree_method='hist',n_jobs=2,random_state=721,eval_metric='logloss').fit(A,y,sample_weight=w)
    return enc,model(X),model(Z),allc,total,dict(train_rows=len(y),train_positives=int(y.sum()),train_negatives=int((~y).sum()),train_unknowns=0,available_positives=sum(int(d['y'].sum()) for d in train))

def predict_enriched(d,m):
    enc,e,t,counts,total,_=m; z=enrich(d); p=[]; q=[]
    for i in range(0,len(d['y']),100000):
        s=slice(i,i+100000); X=hstack([enc.transform(d['cats'][s]),csr_matrix(np.column_stack([d['basic'][s],rarity(d,counts,total,s)]))],format='csr'); Z=hstack([X,csr_matrix(z[s])],format='csr'); p.append(e.predict_proba(X)[:,1]); q.append(t.predict_proba(Z)[:,1])
    return np.concatenate(p),np.concatenate(q)

@njit(cache=True)
def distributions(left,right,p,q,src):
    # Features based only on events within the causal window. Correlated evidence is
    # not treated as independent; mean log odds, not product of probabilities.
    n=len(left); out=np.zeros((n,10),np.float64)
    for i in range(n):
        a,b=left[i],right[i]; top1=0.; top2=0.; top3=0.; logsum=0.; ent=0.; qmax=0.; pmax=0.; sm=np.zeros(3); seen=np.zeros(3,np.int64); high=np.zeros(3,np.int64)
        for j in range(a,b):
            s=.25*p[j]+.75*q[j]; x=min(1-1e-5,max(1e-5,s)); logsum+=math.log(x/(1-x)); ent+=-x*math.log(x)-(1-x)*math.log(1-x)
            if s>=top1: top3=top2; top2=top1; top1=s
            elif s>=top2: top3=top2; top2=s
            elif s>top3: top3=s
            k=src[j]; seen[k]=1; high[k]=max(high[k],int(s>=.7)); sm[k]=max(sm[k],s); pmax=max(pmax,p[j]); qmax=max(qmax,q[j])
        cnt=b-a; div=seen.sum(); highdiv=high.sum(); topmean=(top1+top2+top3)/min(cnt,3); lm=logsum/cnt; prob=1/(1+math.exp(-lm)); source_mean=sm.sum()/max(1,div)
        # Pre-specified bounded aggregation; soft corroboration rather than hard exclusion.
        pooled=(.5*topmean+.3*prob+.2*source_mean)*(.85+.15*min(1.,max(0.,(div-1)/2)))
        out[i,0]=top1;out[i,1]=topmean;out[i,2]=lm;out[i,3]=ent/cnt;out[i,4]=div;out[i,5]=highdiv;out[i,6]=pmax;out[i,7]=qmax;out[i,8]=pooled;out[i,9]=cnt
    return out

def windows(d,p,q,width,hop):
    a=d['arr']; host=d['entity']; edges=np.r_[0,np.flatnonzero(host[1:]!=host[:-1])+1,len(a)]; ls=[];rs=[];ts=[];hs=[]
    for h,(l,r) in enumerate(zip(edges[:-1],edges[1:])):
        t=a[l:r]
        if not len(t): continue
        end=np.unique(t) if hop==0 else (np.unique(t//hop)+1)*hop
        # On timer boundary, events exactly at boundary belong to next tick.
        rr=np.searchsorted(t,end,side='right' if hop==0 else 'left')+l
        ll=np.searchsorted(t,end-width,side='right' if hop==0 else 'left')+l
        ok=rr>ll; ls.append(ll[ok]);rs.append(rr[ok]);ts.append(end[ok]);hs.append(np.full(ok.sum(),h,dtype=np.int32))
    left=np.concatenate(ls);right=np.concatenate(rs);time=np.concatenate(ts);hid=np.concatenate(hs); f=distributions(left,right,p,q,d['src'])
    pos=np.r_[0,np.cumsum(d['y'],dtype=np.int64)]; unk=np.r_[0,np.cumsum(d['unknown'],dtype=np.int64)]
    raw=np.flatnonzero(d['stage']>=0); b=dict(d=d,left=left,right=right,time=time,host=hid,feat=f,pos=pos,unk=unk,raw=raw,sid=d['stage'][raw])
    b['grid']=credited(b,np.arange(len(time)),dedup=False)[0];return b

@njit(cache=True)
def suppress(idx,time,host,cooldown):
    out=np.empty(len(idx),np.int64);n=0; last=-1; prev=-1
    for i in idx:
        if host[i]!=prev or time[i]-last>=cooldown:
            out[n]=i;n+=1;last=time[i];prev=host[i]
    return out[:n]

@njit(cache=True)
def assign_hits(raw,sid,left,right,time,first,hit):
    k=0
    for i in range(len(raw)):
        while k<len(right) and right[k]<=raw[i]: k+=1
        if k==len(right): break
        if raw[i]>=left[k]:
            stage=sid[i]; lat=time[k]-first[stage]
            if 0<=lat<=900 and lat<hit[stage]: hit[stage]=lat

def credited(b,ix,dedup=True):
    d=b['d']; hit=np.full(len(d['first']),np.inf)
    if not len(ix): return hit,0,0
    left=b['left'][ix].copy(); right=b['right'][ix]; time=b['time'][ix]; h=b['host'][ix]
    if dedup and len(ix)>1: left[1:]=np.maximum(left[1:],np.where(h[1:]==h[:-1],right[:-1],left[1:]))
    pos=b['pos'][right]>b['pos'][left]; unk=b['unk'][right]>b['unk'][left]
    # First release whose right edge includes event. A later release cannot claim it again.
    assign_hits(b['raw'],b['sid'],left,right,time,d['first'],hit);return hit,int((~pos).sum()),int((~pos&~unk).sum())

def measure(b,s,th,cd):
    ix=suppress(np.flatnonzero(s>th),b['time'],b['host'],cd); hit,fa,strict=credited(b,ix); good=np.isfinite(hit); d=b['d']; n=len(hit); h=int(good.sum()); available=len(d['physical']); grid=int(np.isfinite(b['grid']).sum())
    assert h<=grid<=available<=n,(h,grid,available,n)
    return dict(hits=h,hits_5m=int((hit<=300).sum()),mapped_stages=n,all_stages=d['all_stages'],available=available,grid_available=grid,miss_unavailable=n-available,miss_bin_deadline=available-grid,miss_policy=grid-h,false_alerts=fa,strict_false_alerts=strict,emitted=len(ix),hours=d['hours'],fa_per_h=fa/d['hours'],recall=h/max(n,1),evidence_precision=(len(ix)-fa)/len(ix) if len(ix) else None,median_latency_s=float(np.median(hit[good])) if h else None)

def thresholds(bs,ss,budget):
    out={1e30}; allscores=[]
    for b,s in zip(bs,ss):
        neg=s[(b['pos'][b['right']]==b['pos'][b['left']])&np.isfinite(s)]; allscores.append(s[np.isfinite(s)]); cap=int(b['d']['hours']*budget)
        if len(neg):
            for multiplier in (.25,.5,1,2,4):
                k=max(0,len(neg)-int(cap*multiplier)-1);out.add(float(np.partition(neg,k)[k]))
    a=np.concatenate(allscores)
    if len(a): out.update(map(float,np.quantile(a,[.5,.9,.98,.995,.999,1.])))
    return sorted(out)

def select_rolling(sets,val,test,kind,budget):
    best=None
    for grid in GRIDS:
        bs=[sets[n][grid] for n in val]; col={'max':0,'pool':8,'temporal':7}[kind]; ss=[b['feat'][:,col] for b in bs]
        for th in thresholds(bs,ss,budget):
            for cd in COOLDOWNS:
                mm=[measure(b,s,th,cd) for b,s in zip(bs,ss)]; r,f=v5.pool(mm); worst=max(m['fa_per_h'] for m in mm); rr=np.array([m['recall'] for m in mm]); objective=rr.mean()-.25*rr.std()
                if worst>budget+1e-9: continue
                key=(-objective,-r,f,grid,cd,-th)
                if best is None or key<best[0]: best=(key,grid,cd,th,r,f,worst)
    _,grid,cd,th,r,f,worst=best; b=sets[test][grid];m=measure(b,b['feat'][:,{'max':0,'pool':8,'temporal':7}[kind]],th,cd)
    return dict(width=grid[0],hop=grid[1],cooldown=cd,score_kind=kind,threshold=th,validation_recall=r,validation_fa=f,validation_worst_fa=worst,**m)

def fixed_select(bins,val,test,kind,budget):
    best=None
    for w in v5.WIDTHS:
        bs=[bins[n][w] for n in val]
        for ms in (1,2,3):
            ss=[v5.score(b,kind,ms) for b in bs];th=v5.calibrate(bs,ss,budget,True);mm=[v5.metrics(b,s,th) for b,s in zip(bs,ss)];r,f=v5.pool(mm);worst=max(m['fa_per_h'] for m in mm);rr=np.array([m['recall'] for m in mm]);key=(-(rr.mean()-.25*rr.std()),-r,f,w,ms)
            if best is None or key<best[0]:best=(key,w,ms,th,r,f,worst)
    _,w,ms,th,r,f,worst=best;b=bins[test][w];return dict(width=w,hop=w,cooldown=w,score_kind=kind,threshold=th,validation_recall=r,validation_fa=f,validation_worst_fa=worst,**v5.metrics(b,v5.score(b,kind,ms),th))

def fold(data,test,seed):
    names=sorted(data);i=names.index(test);val=[names[(i+j)%len(names)] for j in (1,2,3)];train=[n for n in names if n not in val+[test]]
    old=v5.fit_models([data[n] for n in train]);new=fit_enriched([data[n] for n in train]);assert new[-1]['train_positives']==new[-1]['available_positives'];P={n:v5.predict(data[n],old) for n in val+[test]};Q={n:predict_enriched(data[n],new) for n in val+[test]}
    bins={n:{w:v5.make_bins(data[n],*P[n],w) for w in v5.WIDTHS} for n in val+[test]};roll={n:{g:windows(data[n],*P[n],*g) for g in GRIDS} for n in val+[test]};rich={n:{g:windows(data[n],*Q[n],*g) for g in GRIDS} for n in val+[test]}
    rows=[]
    for fam in FAMILIES:
        for budget in BUDGETS:
            if fam in FAMILIES[:2]:m=fixed_select(bins,val,test,'count' if fam=='count_fixed' else 'event',budget)
            else: m=select_rolling(roll if fam.endswith('legacy') else rich,val,test,'max' if 'max' in fam else 'temporal' if 'temporal' in fam else 'pool',budget)
            assert m['validation_worst_fa']<=budget+1e-9
            rows.append(dict(test=test,seed=seed,train=';'.join(train),validation=';'.join(val),policy=fam,budget=budget,test_feasible=bool(m['fa_per_h']<=budget+1e-9),**m))
    d=data[test];known=~d['unknown'];diag=[]
    for kind,p in zip(('legacy_event','legacy_temporal','enriched_event','enriched_temporal'),(*P[test],*Q[test])):
        y=d['y'][known];pp=p[known];both=np.unique(y).size==2;diag.append(dict(test=test,seed=seed,model=kind,n=len(y),positives=int(y.sum()),unknown=int(d['unknown'].sum()),auroc=float(roc_auc_score(y,pp)) if both else None,auprc=float(average_precision_score(y,pp)) if both else None,**new[-1]))
    return rows,diag

def configuration(root,condition,seeds,test):
    return dict(version='v7.0',condition=condition,seeds=list(seeds),test_scenario=test,budgets=list(BUDGETS),grids=[list(g) for g in GRIDS],cooldowns=list(COOLDOWNS),families=list(FAMILIES),input_sha256={n:hashlib.file_digest((root/n).open('rb'),'sha256').hexdigest() for n in ('alerts.parquet','labels.parquet','stages.parquet')},code_sha256={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ('run_v7.py','run_v5.py')})

def checkpoint(out,conf):
    # Content-addressed experiment identity; mismatches are not overwritten.
    conf=json.loads(json.dumps(conf,sort_keys=True));out.mkdir(parents=True,exist_ok=True);cfg=out/'config.json'
    if cfg.exists():
        old=json.loads(cfg.read_text());diff={k:(old.get(k),conf.get(k)) for k in old.keys()|conf.keys() if old.get(k)!=conf.get(k)}
        if diff: raise ValueError(f'Checkpoint configuration differs: {diff}')
    else:
        if list(out.glob('[0-9]*_*.json')): raise ValueError('Existing results without config')
        tmp=cfg.with_suffix('.tmp');tmp.write_text(json.dumps(conf,indent=2));tmp.replace(cfg)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--normalized',required=True);ap.add_argument('--out',required=True);ap.add_argument('--condition',choices=CONDITIONS,required=True);ap.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));ap.add_argument('--test-scenario');args=ap.parse_args();root=Path(args.normalized);out=Path(args.out);conf=configuration(root,args.condition,args.seeds,args.test_scenario);checkpoint(out,conf)
    a=pd.read_parquet(root/'alerts.parquet',columns=['alert_id','scenario','entity','event_time','source','severity','category']);l=pd.read_parquet(root/'labels.parquet',columns=['alert_id','label_status','stage_id']);s=pd.read_parquet(root/'stages.parquet');df=a.merge(l,on='alert_id',validate='one_to_one');del a,l;names=sorted(df.scenario.unique());assert len(names)==8;assert set(df.label_status.unique())<= {'known_positive','known_negative','unknown'}
    for seed in args.seeds:
        todo=[n for n in ([args.test_scenario] if args.test_scenario else names) if not (out/f'{seed}_{n}.json').exists()]
        if not todo:continue
        data={n:v5.replay(df[df.scenario==n],s[s.scenario==n],seed+j*10000,args.condition) for j,n in enumerate(names)}
        for test in todo:
            rows,diag=fold(data,test,seed);path=out/f'{seed}_{test}.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(rows=rows,diagnostics=diag),allow_nan=False));tmp.replace(path);print(args.condition,seed,test,'completed',flush=True)
    jobs=[json.loads((out/f'{seed}_{n}.json').read_text()) for seed in args.seeds for n in ([args.test_scenario] if args.test_scenario else names)];pd.DataFrame([r for j in jobs for r in j['rows']]).to_csv(out/'stage_results.csv',index=False);pd.DataFrame([r for j in jobs for r in j['diagnostics']]).to_csv(out/'event_diagnostics.csv',index=False)
if __name__=='__main__':main()
