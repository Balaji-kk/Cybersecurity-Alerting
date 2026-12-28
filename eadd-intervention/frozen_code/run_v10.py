"""V10 diagnostic-first sequence feature experiment (exploratory AIT-ADS).
Identical replay, known labels, outer scenario folds and sparse-policy calibration
as V9. No test label, absolute timestamp, attack identity or event identifier
is a model input. Label overlap and rank diagnostics are offline only.
"""
import argparse, hashlib, json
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
import run_v9 as v9

VERSION='v10.0'
FAMILIES=('sparse_unbalanced','sparse_stage_balanced','sequence_unbalanced',
          'sequence_stage_balanced','sequence_freshness')
PRIMARY='sequence_unbalanced'
BUDGETS=v9.BUDGETS; SEEDS=v9.SEEDS; CONDITIONS=v9.CONDITIONS; GRIDS=v9.GRIDS
# Freshness is secondary: delay patterns are simulated and may not transfer.
FEATURES=('category_gap','host_gap','source_gap','source_switch_gap',
          'cat_count_60','cat_count_300','cat_count_900','cat_acceleration',
          'cat_share_300','distinct_cat_300','distinct_cat_900',
          'distinct_cat_acceleration','new_host_category',
          'prior_group_sources','prior_group_contains_current_source',
          'prior_group_contains_current_category','last_high_severity_gap')
FRESHNESS=('arrival_lag','out_of_order_amount','out_of_order_flag')

def label_stats(d):
    x=pd.DataFrame({'token':d['cats'][:,1],
                    'severity':d['basic'][:,0],
                    'label':np.where(d['unknown'],2,d['y'].astype(np.int8))})
    s=x.groupby(['token','severity','label'],sort=False).size().unstack(fill_value=0).reindex(columns=[0,1,2],fill_value=0)
    s.columns=['negative','positive','unknown']
    return s.groupby(level='token',sort=False).sum(),s

@njit(cache=True)
def seq_kernel(a,host,src,cat,sev,event,ncat):
    n=len(a);out=np.zeros((n,len(FEATURES)),np.float32)
    fresh=np.zeros((n,len(FRESHNESS)),np.float32)
    # Process complete same-arrival-time groups. Only the earlier groups enter history.
    start=0
    while start<n:
        end=start+1
        while end<n and host[end]==host[start]:end+=1
        lastcat=np.full(ncat,-1,np.int64);lastsource=np.full(3,-1,np.int64)
        prevcat=np.full(ncat,-1,np.int64)
        cnt=np.zeros((3,ncat),np.int64);distinct=np.zeros(3,np.int64)
        ptr=np.full(3,start,np.int64);windows=np.array([60,300,900])
        last=-1;lasthi=-1;prev_mask=0;prev_time=-2;max_event=-np.inf;i=start
        while i<end:
            t=a[i];r=i+1
            while r<end and a[r]==t:r+=1
            for k in range(3):
                while ptr[k]<i and a[ptr[k]]<=t-windows[k]:
                    c=cat[ptr[k]];cnt[k,c]-=1
                    if cnt[k,c]==0:distinct[k]-=1
                    ptr[k]+=1
            for j in range(i,r):
                c=cat[j];s=src[j];switch=-1
                for q in range(3):
                    if q!=s:switch=max(switch,lastsource[q])
                out[j,0]=np.log1p(min(3600,t-lastcat[c]) if lastcat[c]>=0 else 3600)
                out[j,1]=np.log1p(min(3600,t-last) if last>=0 else 3600)
                out[j,2]=np.log1p(min(3600,t-lastsource[s]) if lastsource[s]>=0 else 3600)
                out[j,3]=np.log1p(min(3600,t-switch) if switch>=0 else 3600)
                for k in range(3):out[j,4+k]=np.log1p(cnt[k,c])
                out[j,7]=np.log1p((cnt[0,c]/60.)/(cnt[2,c]/900.+1e-6))
                out[j,8]=cnt[1,c]/max(1,i-ptr[1])
                out[j,9]=np.log1p(distinct[1]);out[j,10]=np.log1p(distinct[2])
                out[j,11]=np.log1p((distinct[0]/60.)/(distinct[2]/900.+1e-6))
                out[j,12]=int(lastcat[c]<0)
                out[j,13]=float(int((prev_mask&1)>0)+int((prev_mask&2)>0)+int((prev_mask&4)>0))
                out[j,14]=int((prev_mask&(1<<s))>0)
                out[j,15]=int(prevcat[c]==prev_time)
                out[j,16]=np.log1p(min(3600,t-lasthi) if lasthi>=0 else 3600)
                fresh[j,0]=np.log1p(max(0.,t-event[j]))
                late=max(0.,max_event-event[j])
                fresh[j,1]=np.log1p(late);fresh[j,2]=int(late>0.)
            # Update history only after all same-time events were scored.
            prev_mask=0
            for j in range(i,r):
                c=cat[j];s=src[j]
                for k in range(3):
                    if cnt[k,c]==0:distinct[k]+=1
                    cnt[k,c]+=1
                lastcat[c]=t;lastsource[s]=t;prevcat[c]=t
                prev_mask|=1<<s
                if sev[j]>=.7:lasthi=t
                max_event=max(max_event,event[j])
            last=t;prev_time=t;i=r
        start=end
    return out,fresh

def enrich_sequence(d,event):
    cat,_=pd.factorize(d['cats'][:,1],sort=False)
    host,_=pd.factorize(d['entity'],sort=False)
    return seq_kernel(d['arr'],host,d['src'],cat,d['basic'][:,0],event,int(cat.max())+1)

def replay_extra(df,stages,seed,condition):
    d=v5.replay(df,stages,seed,condition)
    # Reconstruct original event timestamps in exactly the unchanged V5 arrival order.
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
    event=f.event_time.to_numpy(float)
    d['sequence'],d['freshness']=enrich_sequence(d,event)
    d['category_stats'],d['signature_stats']=label_stats(d)
    d['stage_keys']=sorted(stages.set_index('stage_id').first_positive_time.dropna().index)
    return d

def train_enriched(train):
    # Same sample RNG, rows, preprocessing, positive mass, tree parameters as V9.
    # Only additional sequence features or positive stage weights differ.
    rng=np.random.default_rng(9331)
    tc=[v7.token_counts(d) for d in train];total=sum(len(d['y']) for d in train)
    allc=pd.concat(tc).groupby(level=0).sum()
    blocks=[];audit=[]
    for i,d in enumerate(train):
        ix,raw=v7.samples(d,rng)
        if not len(ix):continue
        other=allc.subtract(tc[i],fill_value=0).clip(lower=0)
        base=np.column_stack([d['basic'][ix],v7.rarity(d,other,total-len(d['y']),ix),v7.enrich(d)[ix]])
        seq=np.column_stack([base,d['sequence'][ix]])
        y=d['y'][ix];w0=v9.weights(d,ix,raw,False);w1=v9.weights(d,ix,raw,True)
        assert y.sum()==d['y'].sum() and not d['unknown'][ix].any()
        blocks.append((d['cats'][ix],seq,d['freshness'][ix],y,w0,w1))
        audit.append(dict(rows=len(ix),positive=int(y.sum()),available_positive=int(d['y'].sum())))
    cats,seq,fresh,y,w0,w1=[np.concatenate([b[j] for b in blocks]) for j in range(6)]
    del blocks
    enc=OneHotEncoder(handle_unknown='ignore',min_frequency=3,dtype=np.float32).fit(cats)
    X=hstack([enc.transform(cats),csr_matrix(seq)],format='csr')
    del cats,seq
    def fit(A,w):
        return XGBClassifier(n_estimators=250,max_depth=5,learning_rate=.05,max_delta_step=1,
                             subsample=.85,colsample_bytree=.9,reg_lambda=5,tree_method='hist',
                             n_jobs=2,random_state=9331,eval_metric='logloss').fit(A,y,sample_weight=w*len(w)/w.sum())
    e=fit(X,w0);b=fit(X,w1);f=fit(hstack([X,csr_matrix(fresh)],format='csr'),w0)
    return enc,e,b,f,allc,total,audit

def predict(d,m):
    enc,a,b,c,tc,total,_=m;z=v7.enrich(d);outs=[[],[],[]]
    for i in range(0,len(d['y']),100000):
        sl=slice(i,i+100000)
        seq=np.column_stack([d['basic'][sl],v7.rarity(d,tc,total,sl),z[sl],d['sequence'][sl]])
        X=hstack([enc.transform(d['cats'][sl]),csr_matrix(seq)],format='csr')
        outs[0].append(a.predict_proba(X)[:,1]);outs[1].append(b.predict_proba(X)[:,1])
        outs[2].append(c.predict_proba(hstack([X,csr_matrix(d['freshness'][sl])],format='csr'))[:,1])
    return tuple(np.concatenate(o) for o in outs)

@njit(cache=True)
def rolling_max(left,right,s):
    # Monotone window edges (global arrival array grouped by host).
    queue=np.empty(len(s),np.int64);head=0;tail=0;cursor=0
    out=np.zeros(len(left),np.float64)
    for i in range(len(left)):
        l,r=left[i],right[i]
        while head<tail and queue[head]<l:head+=1
        cursor=max(cursor,l)
        while cursor<r:
            while head<tail and s[queue[tail-1]]<=s[cursor]:tail-=1
            queue[tail]=cursor;tail+=1;cursor+=1
        if head<tail:out[i]=s[queue[head]]
    return out

def bins(d,scores,width,hop):
    # Identical timer geometry to V9, inexpensive sparse maxima for all models.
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
    raw=np.flatnonzero(d['stage']>=0)
    b=dict(d=d,left=left,right=right,time=time,host=host,fresh=fresh,
           raw_scores=np.column_stack([rolling_max(left,right,scores[fam]) for fam in FAMILIES]),
           pos=np.r_[0,np.cumsum(d['y'],dtype=np.int64)],unk=np.r_[0,np.cumsum(d['unknown'],dtype=np.int64)],
           raw=raw,sid=d['stage'][raw])
    b['grid']=v7.credited(b,np.arange(len(time)),dedup=False)[0]
    return b

def fit_rank(bs):
    refs=[]
    for j in range(len(FAMILIES)):
        arrays=[]
        for b in bs:
            neg=b['fresh']&(b['pos'][b['right']]==b['pos'][b['left']])
            x=np.sort(b['raw_scores'][neg,j])
            if len(x):arrays.append(x)
        if not arrays:raise ValueError('No validation nonpositive windows')
        refs.append(arrays)
    return refs

def tail_fraction(s,arrays):
    s=np.asarray(s);tail=np.zeros(s.shape,float)
    for x in arrays:tail+=(len(x)-np.searchsorted(x,s,'left')+1)/(len(x)+1)
    return tail/len(arrays)

def rank_transform(b,refs):
    return {fam:-np.log10(tail_fraction(b['raw_scores'][:,j],refs[j])) for j,fam in enumerate(FAMILIES)}

def combine_stats(data,train):
    cats=pd.concat([data[n]['category_stats'] for n in train]).groupby(level=0,sort=False).sum()
    sigs=pd.concat([data[n]['signature_stats'] for n in train]).groupby(level=[0,1],sort=False).sum()
    coverage=pd.concat([pd.Series(1,index=data[n]['category_stats'].index) for n in train]).groupby(level=0,sort=False).sum()
    return cats,sigs,coverage

def diagnostic(data,train,val,test,score_by_name):
    # Post-hoc test-label analysis only; no outputs feed training or policy selection.
    d=data[test];cats,sigs,cov=combine_stats(data,train)
    test_sig=d['signature_stats'];tscores=score_by_name[test]
    stage_rows=[];category_rows=[];rank_rows=[]
    neg=~d['y'];neg_refs={fam:np.sort(tscores[fam][neg]) for fam in FAMILIES}
    val_refs={fam:[np.sort(score_by_name[n][fam][~data[n]['y']]) for n in val if (~data[n]['y']).any()] for fam in FAMILIES}
    for k,key in enumerate(d['stage_keys']):
        ix=np.flatnonzero((d['stage']==k)&(d['arr']>=d['first'][k])&(d['arr']<=d['first'][k]+900))
        n=len(ix)
        if n:
            tokens=pd.Index(d['cats'][ix,1],name='token')
            sig_index=pd.MultiIndex.from_arrays([tokens,d['basic'][ix,0]],names=['token','severity'])
            a=cats.reindex(tokens,fill_value=0).to_numpy();b=sigs.reindex(sig_index,fill_value=0).to_numpy()
            o=test_sig.reindex(sig_index,fill_value=0).to_numpy();coverage=cov.reindex(tokens,fill_value=0).to_numpy()
            unseen=~a.any(1)
            values=dict(unseen_category_events=int(unseen.sum()),category_seen_positive_events=int((a[:,1]>0).sum()),
                        category_seen_negative_events=int((a[:,0]>0).sum()),category_seen_unknown_events=int((a[:,2]>0).sum()),
                        signature_seen_positive_events=int((b[:,1]>0).sum()),signature_seen_negative_events=int((b[:,0]>0).sum()),
                        signature_seen_unknown_events=int((b[:,2]>0).sum()),
                        test_signature_shared_negative_events=int((o[:,0]>0).sum()),
                        test_signature_shared_unknown_events=int((o[:,2]>0).sum()),
                        distinct_categories=int(tokens.nunique()),distinct_sources=int(np.unique(d['src'][ix]).size),
                        mean_fit_scenario_coverage=float(coverage.mean()))
            # One row per stage/category token, privacy-preserving stable identifier.
            for token,count in pd.Series(tokens).value_counts().items():
                x=cats.loc[token].to_dict() if token in cats.index else dict(negative=0,positive=0,unknown=0)
                category_rows.append(dict(stage_id=str(key),category_hash=hashlib.sha256(str(token).encode()).hexdigest()[:16],
                                          source=str(token).split('|',1)[0],positive_events=int(count),
                                          fitting_negative=int(x['negative']),fitting_positive=int(x['positive']),fitting_unknown=int(x['unknown']),
                                          fitting_scenarios=int(cov.get(token,0))))
        else:
            values={k:0 for k in ('unseen_category_events','category_seen_positive_events','category_seen_negative_events',
                                  'category_seen_unknown_events','signature_seen_positive_events','signature_seen_negative_events',
                                  'signature_seen_unknown_events','test_signature_shared_negative_events','test_signature_shared_unknown_events',
                                  'distinct_categories','distinct_sources','mean_fit_scenario_coverage')}
        stage_rows.append(dict(stage_id=str(key),arrived_events=n,**values))
        for fam in FAMILIES:
            if n:
                best=float(tscores[fam][ix].max())
                vf=float(tail_fraction(best,val_refs[fam])) if val_refs[fam] else None
                tf=float(tail_fraction(best,[neg_refs[fam]])) if len(neg_refs[fam]) else None
                med=float(np.median(tscores[fam][ix]))
            else:best=vf=tf=med=None
            rank_rows.append(dict(stage_id=str(key),model=fam,arrived_events=n,max_event_score=best,
                                  median_event_score=med,validation_nonpositive_tail=vf,test_nonpositive_tail=tf))
    return stage_rows,category_rows,rank_rows

def fold(data,test,seed):
    names=sorted(data);i=names.index(test);val=[names[(i+j)%len(names)] for j in (1,2,3)];train=[n for n in names if n not in val+[test]]
    legacy=v9.fit_pair([data[n] for n in train]);new=train_enriched([data[n] for n in train])
    scores={};sets={};ranks={};diags=[]
    for n in val+[test]:
        u,z=v9.predict_pair(data[n],legacy);a,b,c=predict(data[n],new)
        scores[n]=dict(zip(FAMILIES,(u,z,a,b,c)))
        sets[n]={g:bins(data[n],scores[n],*g) for g in GRIDS};ranks[n]={}
        if n==test:
            known=~data[n]['unknown'];y=data[n]['y'][known]
            for fam,sc in scores[n].items():
                both=np.unique(y).size==2
                diags.append(dict(model=fam,n=int(known.sum()),positives=int(y.sum()),
                                  auroc=float(roc_auc_score(y,sc[known])) if both else None,
                                  auprc=float(average_precision_score(y,sc[known])) if both else None))
    for g in GRIDS:
        refs=fit_rank([sets[n][g] for n in val])
        for n in val+[test]:ranks[n][g]=rank_transform(sets[n][g],refs)
    stage_audit,cat_audit,rank_audit=diagnostic(data,train,val,test,scores)
    rows=[];details=[];cache={}
    for fam in FAMILIES:
        for budget in BUDGETS:
            cfg=v9.select(sets,ranks,val,fam,budget,cache);g=(cfg['width'],cfg['hop']);b=sets[test][g];s=ranks[test][g][fam]
            m,ix=v9.evaluate(b,s,cfg['threshold'],cfg['cooldown'],0)
            assert cfg['validation_worst_fa']<=budget+1e-9 and cfg['validation_precision']>=v9.PRECISION-1e-9
            dd=v9.detail(b,s,ix,cfg['threshold'],0,data[test]['stage_keys'])
            assert sum(z['detected'] for z in dd)==m['hits']
            details.extend(dict(policy=fam,budget=budget,**z) for z in dd)
            rows.append(dict(train=';'.join(train),validation=';'.join(val),policy=fam,budget=budget,
                             test_feasible=bool(m['fa_per_h']<=budget+1e-9),score_kind=fam,**cfg,**m))
    audit=[dict(fitting_scenario=n,outer_train=';'.join(train),outer_validation=';'.join(val),**a) for n,a in zip(train,new[-1])]
    def prefix(rows):return [dict(test=test,seed=seed,**r) for r in rows]
    return {key:prefix(x) for key,x in [('rows',rows),('details',details),('diagnostics',diags),('audit',audit),
                                       ('stage_audit',stage_audit),('category_audit',cat_audit),('rank_audit',rank_audit)]}

def config(root,condition,seeds,test):
    c=v9.configuration(root,condition,seeds,test)
    c.update(version=VERSION,families=list(FAMILIES),primary=PRIMARY,sequence_features=list(FEATURES),freshness_features=list(FRESHNESS))
    c['code_sha256']['run_v10.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return c

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--normalized',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--condition',required=True,choices=CONDITIONS);ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--test-scenario')
    args=ap.parse_args();root=Path(args.normalized);out=Path(args.out);v7.checkpoint(out,config(root,args.condition,args.seeds,args.test_scenario))
    alerts=pd.read_parquet(root/'alerts.parquet',columns=['alert_id','scenario','entity','event_time','source','severity','category'])
    labels=pd.read_parquet(root/'labels.parquet',columns=['alert_id','label_status','stage_id']);stages=pd.read_parquet(root/'stages.parquet')
    df=alerts.merge(labels,on='alert_id',validate='one_to_one');del alerts,labels
    names=sorted(df.scenario.unique());assert len(names)==8
    test_names=[args.test_scenario] if args.test_scenario else names;assert set(test_names)<=set(names)
    for seed in args.seeds:
        todo=[n for n in test_names if not (out/f'{seed}_{n}.json').exists()]
        if not todo:continue
        data={n:replay_extra(df[df.scenario==n],stages[stages.scenario==n],seed+j*10000,args.condition) for j,n in enumerate(names)}
        for test in todo:
            result=fold(data,test,seed);path=out/f'{seed}_{test}.json';tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(path)
            print(args.condition,seed,test,'completed',flush=True)
    jobs=[json.loads((out/f'{seed}_{n}.json').read_text()) for seed in args.seeds for n in test_names]
    for key,name in [('rows','stage_results'),('details','stage_details'),('diagnostics','event_diagnostics'),
                     ('audit','training_audit'),('stage_audit','feature_overlap_audit'),('category_audit','category_audit'),('rank_audit','stage_rank_audit')]:
        pd.DataFrame([r for j in jobs for r in j[key]]).to_csv(out/(name+'.csv'),index=False)
if __name__=='__main__':main()
