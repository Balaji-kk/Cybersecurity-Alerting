"""EDAR V9, exploratory AIT-ADS. Stage-balanced fitting, sparse/dense fusion and
bounded alert reassessment. Labels enter fitting, validation, and offline evaluation
only; no stage identifiers, true stage density, or host/scenario identity in scores.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
import run_v5 as v5
import run_v7 as v7

VERSION='v9.0'
BUDGETS=v7.BUDGETS; SEEDS=v7.SEEDS; CONDITIONS=v7.CONDITIONS
FAMILIES=('count_fixed','rolling_pool_enriched','dense_matched','sparse_unbalanced',
          'sparse_stage_balanced','fusion_immediate','fusion_fixed_wait','fusion_reassess')
PRIMARY='fusion_reassess'
GRIDS=((300,30),(900,60))
WAIT=120; REVIEW=60; MAX_REVIEWS=2; LOWER=.8; CONFIRM=.9; MIN_GAIN=.10; PRECISION=.85
POS_MASS=.25

def weights(d,ix,raw,balanced):
    y=d['y'][ix]; neg=~y; w=np.zeros(len(ix),float)
    if y.any():
        if balanced:
            # Equal total mass per mapped stage within each fitting scenario.
            # Unmapped confirmed positives constitute a single additional stratum.
            _,inv,n=np.unique(d['stage'][ix][y],return_inverse=True,return_counts=True)
            w[y]=1./n[inv]
        else: w[y]=1.
        w[y]*=POS_MASS/w[y].sum()
    if neg.any():
        w[neg]=raw[neg]; w[neg]*=(1-POS_MASS)/w[neg].sum()
    return w

def fit_pair(train):
    rng=np.random.default_rng(9331)
    tc=[v7.token_counts(d) for d in train]; total=sum(len(d['y']) for d in train)
    allc=pd.concat(tc).groupby(level=0).sum()
    blocks=[]; audit=[]
    for i,d in enumerate(train):
        ix,raw=v7.samples(d,rng)
        if not len(ix): continue
        other=allc.subtract(tc[i],fill_value=0).clip(lower=0)
        x=np.column_stack([d['basic'][ix],v7.rarity(d,other,total-len(d['y']),ix),v7.enrich(d)[ix]])
        w0=weights(d,ix,raw,False); w1=weights(d,ix,raw,True)
        y=d['y'][ix]; assert y.sum()==d['y'].sum(); assert not d['unknown'][ix].any()
        groups=d['stage'][ix][y]; masses=[w1[y][groups==g].sum() for g in np.unique(groups)]
        if masses: assert np.allclose(masses,masses[0])
        blocks.append((d['cats'][ix],x,y,w0,w1))
        audit.append(dict(rows=len(ix),positive=int(y.sum()),available_positive=int(d['y'].sum()),
                          stages=int(len(np.unique(groups[groups>=0]))),unmapped_positive=int((groups<0).sum()),
                          positive_mass=float(w1[y].sum()),negative_mass=float(w1[~y].sum()),
                          stage_mass_min=float(min(masses)) if masses else None,
                          stage_mass_max=float(max(masses)) if masses else None))
    cats,x,y,w0,w1=[np.concatenate([b[j] for b in blocks]) for j in range(5)]
    assert len(np.unique(y))==2
    enc=OneHotEncoder(handle_unknown='ignore',min_frequency=3,dtype=np.float32).fit(cats)
    X=hstack([enc.transform(cats),csr_matrix(x)],format='csr')
    def fit(w):
        w=w*len(w)/w.sum()
        return XGBClassifier(n_estimators=250,max_depth=5,learning_rate=.05,
                             max_delta_step=1,subsample=.85,colsample_bytree=.9,
                             reg_lambda=5,tree_method='hist',n_jobs=2,
                             random_state=9331,eval_metric='logloss').fit(X,y,sample_weight=w)
    return enc,fit(w0),fit(w1),allc,total,audit

def predict_pair(d,m):
    enc,u,b,tc,total,_=m; z=v7.enrich(d); U=[]; B=[]
    for i in range(0,len(d['y']),100000):
        s=slice(i,i+100000)
        x=np.column_stack([d['basic'][s],v7.rarity(d,tc,total,s),z[s]])
        X=hstack([enc.transform(d['cats'][s]),csr_matrix(x)],format='csr')
        U.append(u.predict_proba(X)[:,1]); B.append(b.predict_proba(X)[:,1])
    return np.concatenate(U),np.concatenate(B)

@njit(cache=True)
def sparse_features(left,right,shortleft,u,b):
    out=np.empty((len(left),3),np.float64)
    for i in range(len(left)):
        a,c=left[i],right[i]; m0=0.;m1=0.;high=0
        for j in range(a,c):
            m0=max(m0,u[j]);m1=max(m1,b[j])
        for j in range(shortleft[i],c):
            high+=int(b[j]>=.5)
        out[i,0]=m0;out[i,1]=m1;out[i,2]=high
    return out

def timer_windows(d,p,q,u,z,width,hop):
    # For each occupied arrival bin add timer ticks up to WAIT seconds afterwards.
    # Every potential pending candidate thus has an exact deadline tick, even if
    # no more telemetry arrives. Events at tick t are first visible at t+hop.
    a=d['arr']; entity=d['entity']; edges=np.r_[0,np.flatnonzero(entity[1:]!=entity[:-1])+1,len(a)]
    ls=[];rs=[];ts=[];hs=[];sh=[];new=[]
    for h,(l,r) in enumerate(zip(edges[:-1],edges[1:])):
        t=a[l:r]
        if not len(t): continue
        occupied=(np.unique(t//hop)+1)*hop
        end=np.unique(np.concatenate([occupied+offset for offset in range(0,WAIT+1,hop)]))
        rr=np.searchsorted(t,end,'left')+l
        ll=np.searchsorted(t,end-width,'left')+l
        sl=np.searchsorted(t,end-60,'left')+l
        ok=rr>ll
        ls.append(ll[ok]);rs.append(rr[ok]);ts.append(end[ok]);hs.append(np.full(ok.sum(),h,np.int32));sh.append(sl[ok])
        new.append(np.isin(end[ok],occupied))
    left,right,time,host,shortleft,fresh=map(np.concatenate,(ls,rs,ts,hs,sh,new))
    f=v7.distributions(left,right,p,q,d['src']); sparse=sparse_features(left,right,shortleft,u,z)
    raw=np.flatnonzero(d['stage']>=0)
    b=dict(d=d,left=left,right=right,time=time,host=host,fresh=fresh,
           raw_scores=np.column_stack([f[:,8],sparse[:,:2]]),density=sparse[:,2],
           pos=np.r_[0,np.cumsum(d['y'],dtype=np.int64)],
           unk=np.r_[0,np.cumsum(d['unknown'],dtype=np.int64)],raw=raw,sid=d['stage'][raw])
    b['grid']=v7.credited(b,np.arange(len(time)),dedup=False)[0]
    return b

def fit_rank(bs):
    # Equal validation-scenario weight, unknowns treated conservatively as nonpositive.
    # Fit only on occupied windows; no test data or labels enter the transform.
    refs=[]
    for j in range(3):
        arrays=[]
        for b in bs:
            neg=b['fresh']&(b['pos'][b['right']]==b['pos'][b['left']])
            x=np.sort(b['raw_scores'][neg,j])
            if len(x): arrays.append(x)
        if not arrays: raise ValueError('No validation nonpositive windows for rank calibration')
        refs.append(arrays)
    return refs

def transform(b,refs):
    cols=[]
    for j,arrays in enumerate(refs):
        s=b['raw_scores'][:,j]
        tail=np.zeros(len(s),float)
        for x in arrays: tail+=(len(x)-np.searchsorted(x,s,'left')+1)/(len(x)+1)
        cols.append(-np.log10(tail/len(arrays)))
    dense,u,z=cols
    # Observed count of high-scoring events, NOT true attack-stage volume.
    g=np.minimum(1.,np.log1p(b['density'])/np.log(5.))
    fused=np.maximum(dense*(.9+.1*g),z*(1.-.1*g))
    return dict(dense_matched=dense,sparse_unbalanced=u,sparse_stage_balanced=z,
                fusion_immediate=fused,fusion_fixed_wait=fused,fusion_reassess=fused)

@njit(cache=True)
def decisions(score,time,host,right,fresh,threshold,cooldown,mode):
    # mode 0: immediate; 1: fixed wait; 2: adaptive release + at most two reviews.
    emitted=np.empty(len(time),np.int64); n=0
    starts=0; reviews=0; expiry=0; early=0; deferred=0
    last=-10**15; prior_host=-1; pending=-1; start_right=-1; start_score=0.; next_review=-1
    for i in range(len(time)):
        t=time[i]
        if host[i]!=prior_host:
            prior_host=host[i];last=-10**15;pending=-1
        if t-last<cooldown: continue
        s=score[i]; fire=False; was_pending=pending>=0
        if mode==0:
            fire=fresh[i] and s>threshold
        elif mode==1:
            if pending>=0:
                if t>=pending+WAIT:
                    reviews+=1;fire=s>threshold
                    if not fire: expiry+=1
                    pending=-1
            elif fresh[i] and s>LOWER*threshold:
                pending=t;starts+=1
        else:
            if fresh[i] and s>threshold:
                fire=True
            elif pending>=0 and t>=next_review:
                reviews+=1
                # Reassessment may use the lower confirmation threshold only
                # with newly arrived evidence and a strictly increased score.
                fire=(right[i]>start_right and s>CONFIRM*threshold and s>start_score+MIN_GAIN)
                if not fire:
                    if t>=pending+WAIT: expiry+=1;pending=-1
                    else: next_review+=REVIEW
            elif pending<0 and fresh[i] and s>LOWER*threshold:
                pending=t;start_right=right[i];start_score=s;next_review=t+REVIEW;starts+=1
        if fire:
            emitted[n]=i;n+=1;last=t;pending=-1
            if was_pending: deferred+=1
            else: early+=1
    return emitted[:n],starts,reviews,expiry,early,deferred

def mode_for(fam):
    return 1 if fam=='fusion_fixed_wait' else 2 if fam=='fusion_reassess' else 0

def metrics(b,ix):
    hit,fa,strict=v7.credited(b,ix);d=b['d'];good=np.isfinite(hit)
    n=len(hit);h=int(good.sum());available=len(d['physical']);grid=int(np.isfinite(b['grid']).sum())
    assert h<=grid<=available<=n
    return dict(hits=h,hits_5m=int((hit<=300).sum()),mapped_stages=n,all_stages=d['all_stages'],
                available=available,grid_available=grid,miss_unavailable=n-available,
                miss_bin_deadline=available-grid,miss_policy=grid-h,false_alerts=fa,
                strict_false_alerts=strict,emitted=len(ix),hours=d['hours'],fa_per_h=fa/d['hours'],
                recall=h/max(n,1),evidence_precision=(len(ix)-fa)/len(ix) if len(ix) else None,
                median_latency_s=float(np.median(hit[good])) if h else None)

def evaluate(b,score,th,cd,mode):
    ix,starts,reviews,expiry,early,deferred=decisions(score,b['time'],b['host'],b['right'],b['fresh'],th,cd,mode)
    m=metrics(b,ix)
    return dict(**m,pending_started=int(starts),reassessment_checks=int(reviews),pending_expired=int(expiry),
                immediate_releases=int(early),deferred_releases=int(deferred)),ix

def candidates(bs,ss,budget):
    out={0.,1e30}
    for b,s in zip(bs,ss):
        neg=s[b['fresh']&(b['pos'][b['right']]==b['pos'][b['left']])]
        if not len(neg): continue
        cap=b['d']['hours']*budget
        for mul in (.25,1,4):
            k=max(0,len(neg)-int(cap*mul)-1);out.add(float(np.partition(neg,k)[k]))
        out.update(map(float,np.quantile(neg,[.95,.99,.999,1.])))
    return sorted(out)

def select(sets,scores,val,fam,budget,cache):
    best=None;mode=mode_for(fam)
    for grid in GRIDS:
        bs=[sets[n][grid] for n in val];ss=[scores[n][grid][fam] for n in val]
        for th in candidates(bs,ss,budget):
            for cd in v7.COOLDOWNS:
                ck=(fam,grid,th,cd)
                if ck not in cache:cache[ck]=[evaluate(b,s,th,cd,mode)[0] for b,s in zip(bs,ss)]
                ms=cache[ck];r,f=v5.pool(ms);worst=max(m['fa_per_h'] for m in ms)
                em=sum(m['emitted'] for m in ms);fa=sum(m['false_alerts'] for m in ms);prec=1-fa/em if em else 1.
                if worst>budget+1e-9 or prec<PRECISION-1e-9:continue
                rr=np.array([m['recall'] for m in ms]);objective=rr.mean()-.25*rr.std()
                key=(-objective,-r,f,-prec,grid,cd,-th)
                if best is None or key<best[0]:best=(key,grid,cd,th,r,f,worst,prec)
    _,grid,cd,th,r,f,worst,prec=best
    return dict(width=grid[0],hop=grid[1],cooldown=cd,threshold=th,validation_recall=r,
                validation_fa=f,validation_worst_fa=worst,validation_precision=prec)

def detail(b,s,ix,th,mode,keys):
    d=b['d']; actual=v7.credited(b,ix)[0]
    above=v7.credited(b,np.flatnonzero(s>th),dedup=False)[0];out=[]
    for k,key in enumerate(keys):
        rs=b['raw'][b['sid']==k]; avail=k in d['physical']; grid=np.isfinite(b['grid'][k]);det=np.isfinite(actual[k]);op=np.isfinite(above[k])
        reason='detected' if det else 'unavailable' if not avail else 'window_deadline' if not grid else 'below_threshold' if not op else 'decision_or_suppression'
        out.append(dict(stage_id=str(key),reason=reason,available=bool(avail),window_available=bool(grid),
                        high_threshold_opportunity=bool(op),detected=bool(det),latency_s=float(actual[k]) if det else None,
                        arrived_mapped_events_by_deadline=int(((d['arr'][rs]>=d['first'][k])&(d['arr'][rs]<=d['first'][k]+900)).sum())))
    return out

def fold(data,test,seed):
    names=sorted(data);i=names.index(test);val=[names[(i+j)%len(names)] for j in (1,2,3)];train=[n for n in names if n not in val+[test]]
    legacy=v7.fit_enriched([data[n] for n in train]);pair=fit_pair([data[n] for n in train])
    bins={};control={};sets={};scores={};diags=[]
    for n in val+[test]:
        d=data[n];p,q=v7.predict_enriched(d,legacy);u,z=predict_pair(d,pair)
        zeros=np.zeros(len(p))
        bins[n]={w:v5.make_bins(d,zeros,zeros,w) for w in v5.WIDTHS}
        control[n]={g:v7.windows(d,p,q,*g) for g in v7.GRIDS}
        sets[n]={g:timer_windows(d,p,q,u,z,*g) for g in GRIDS};scores[n]={}
        if n==test:
            known=~d['unknown']; y=d['y'][known]
            for fam,sc in [('v7_event',p),('v7_temporal',q),('sparse_unbalanced',u),('sparse_stage_balanced',z)]:
                both=np.unique(y).size==2
                diags.append(dict(test=test,seed=seed,model=fam,n=int(known.sum()),positives=int(y.sum()),
                                  auroc=float(roc_auc_score(y,sc[known])) if both else None,
                                  auprc=float(average_precision_score(y,sc[known])) if both else None))
    for grid in GRIDS:
        refs=fit_rank([sets[n][grid] for n in val])
        for n in val+[test]: scores[n][grid]=transform(sets[n][grid],refs)
    rows=[];details=[];cache={};keys=data[test].get('stage_keys',list(range(len(data[test]['first']))))
    for fam in FAMILIES:
        for budget in BUDGETS:
            dd=[]
            if fam=='count_fixed': m=v7.fixed_select(bins,val,test,'count',budget)
            elif fam=='rolling_pool_enriched':
                m=v7.select_rolling(control,val,test,'pool',budget);b=control[test][(m['width'],m['hop'])];s=b['feat'][:,8]
                ix=v7.suppress(np.flatnonzero(s>m['threshold']),b['time'],b['host'],m['cooldown'])
                dd=detail(b,s,ix,m['threshold'],0,keys)
            else:
                cfg=select(sets,scores,val,fam,budget,cache);grid=(cfg['width'],cfg['hop']);b=sets[test][grid];s=scores[test][grid][fam]
                m,ix=evaluate(b,s,cfg['threshold'],cfg['cooldown'],mode_for(fam))
                m=dict(**cfg,score_kind=fam,**m)
                dd=detail(b,s,ix,cfg['threshold'],mode_for(fam),keys)
            assert m['validation_worst_fa']<=budget+1e-9
            assert m['hits']+m['miss_unavailable']+m['miss_bin_deadline']+m['miss_policy']==m['mapped_stages']
            if dd:
                assert sum(x['detected'] for x in dd)==m['hits']
                details.extend(dict(test=test,seed=seed,policy=fam,budget=budget,**x) for x in dd)
            rows.append(dict(test=test,seed=seed,train=';'.join(train),validation=';'.join(val),policy=fam,
                             budget=budget,test_feasible=bool(m['fa_per_h']<=budget+1e-9),**m))
    audit=[dict(test=test,seed=seed,fitting_scenario=n,outer_train=';'.join(train),
                outer_validation=';'.join(val),**a) for n,a in zip(train,pair[-1])]
    return dict(rows=rows,diagnostics=diags,details=details,audit=audit)

def configuration(root,condition,seeds,test):
    c=v7.configuration(root,condition,seeds,test)
    c.update(version=VERSION,families=list(FAMILIES),policy_grids=[list(g) for g in GRIDS],
             wait=WAIT,review=REVIEW,max_reviews=MAX_REVIEWS,lower=LOWER,confirm=CONFIRM,
             min_gain=MIN_GAIN,precision_target=PRECISION,positive_mass=POS_MASS)
    c['code_sha256']['run_v9.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return c

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--normalized',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--condition',required=True,choices=CONDITIONS);ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    ap.add_argument('--test-scenario');args=ap.parse_args();root=Path(args.normalized);out=Path(args.out)
    v7.checkpoint(out,configuration(root,args.condition,args.seeds,args.test_scenario))
    a=pd.read_parquet(root/'alerts.parquet',columns=['alert_id','scenario','entity','event_time','source','severity','category'])
    l=pd.read_parquet(root/'labels.parquet',columns=['alert_id','label_status','stage_id']);s=pd.read_parquet(root/'stages.parquet')
    df=a.merge(l,on='alert_id',validate='one_to_one');del a,l
    names=sorted(df.scenario.unique());assert len(names)==8
    test_names=[args.test_scenario] if args.test_scenario else names
    assert set(test_names)<=set(names)
    for seed in args.seeds:
        todo=[n for n in test_names if not (out/f'{seed}_{n}.json').exists()]
        if not todo: continue
        data={}
        for j,n in enumerate(names):
            st=s[s.scenario==n];d=v5.replay(df[df.scenario==n],st,seed+j*10000,args.condition)
            d['stage_keys']=sorted(st.set_index('stage_id').first_positive_time.dropna().index);data[n]=d
        for test in todo:
            result=fold(data,test,seed);path=out/f'{seed}_{test}.json';tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(path)
            print(args.condition,seed,test,'completed',flush=True)
    jobs=[json.loads((out/f'{seed}_{n}.json').read_text()) for seed in args.seeds for n in test_names]
    for key,filename in [('rows','stage_results'),('diagnostics','event_diagnostics'),('details','stage_details'),('audit','training_audit')]:
        pd.DataFrame([r for j in jobs for r in j[key]]).to_csv(out/(filename+'.csv'),index=False)
if __name__=='__main__':main()
