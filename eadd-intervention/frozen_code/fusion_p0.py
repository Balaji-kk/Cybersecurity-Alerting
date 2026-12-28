"""V13-P0: matched immediate-release scorer fusion; no specialist or reassessment."""
import hashlib,inspect,time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import run_v5 as v5
import run_v7 as v7
import run_v9 as v9
import run_v10 as v10
import run_v11 as v11
import anchor_fast as af

A=v11.PRIMARY
B='raw_structured_stage_balanced'
C='sparse_stage_balanced'
MODELS=(A,B,C)
STRUCT='structured_only_matched'
SPARSE='sparse_only_matched'
PRIMARY='p0_max_fusion'
SECONDARY='p0_anchor_preferred_fusion'
POLICIES=(A,STRUCT,SPARSE,PRIMARY,SECONDARY)
BUDGETS=v9.BUDGETS
GRIDS=v9.GRIDS
CONDITIONS=v9.CONDITIONS
TAIL_SHA=hashlib.sha256(inspect.getsource(v10.tail_fraction).encode()).hexdigest()
PENALTY=float(np.log10(2))

def split(names,test):
    names=sorted(names);i=names.index(test)
    val=[names[(i+j)%len(names)] for j in (1,2,3)]
    return [n for n in names if n not in val+[test]],val

def aligned_replay(df,st,seed,condition,features):
    # Reproduce the exact V11 replay order to hash ordered original alert IDs.
    # Row hashes are cache integrity metadata, never model features.
    d=v11.replay_payload(df,st,seed,condition,features)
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
    assert f.alert_id.is_unique
    # Length-prefix the exact ordered identifiers, with explicit type information,
    # plus the arrival vector (no ambiguous delimiter joins).
    h=hashlib.sha256()
    for value in f.alert_id:
        b=(type(value).__name__+':'+str(value)).encode('utf-8')
        h.update(len(b).to_bytes(8,'little'));h.update(b)
    h.update(np.asarray(d['arr'],dtype='<i8').tobytes())
    d['_row_sha']=h.hexdigest()
    d['_fast_enrich']=v7.enrich(d);d['_fast_counts']=v7.token_counts(d)
    return d

def fit_selected(train,needed):
    """Exactly the stage-balanced members of V9/V11, sharing all base construction."""
    needed=set(needed)
    assert needed and needed<=set(MODELS)
    rng=np.random.default_rng(9331)
    tc=[d['_fast_counts'] if '_fast_counts' in d else v7.token_counts(d) for d in train]
    total=sum(len(d['y']) for d in train);allc=pd.concat(tc).groupby(level=0).sum()
    raw_needed=bool(needed&{A,B});blocks=[]
    audit=[]
    for i,d in enumerate(train):
        ix,raw_w=v7.samples(d,rng)
        if not len(ix):continue
        other=allc.subtract(tc[i],fill_value=0).clip(lower=0)
        base=np.column_stack([d['basic'][ix],v7.rarity(d,other,total-len(d['y']),ix),
                              (d['_fast_enrich'] if '_fast_enrich' in d else v7.enrich(d))[ix]])
        y=d['y'][ix];w=v9.weights(d,ix,raw_w,True)
        assert y.sum()==d['y'].sum() and not d['unknown'][ix].any()
        blocks.append(dict(base=base,cats=d['cats'][ix],y=y,w=w,
                           rawnum=d['raw_num'][ix] if raw_needed else None,
                           rawcats=d['raw_cats'][ix] if raw_needed else None,
                           text=d['raw_text'][ix] if A in needed else None))
        audit.append(dict(rows=len(ix),positive=int(y.sum()),available_positive=int(d['y'].sum())))
    def cat(k):return np.concatenate([b[k] for b in blocks])
    cats,base,y,w=map(cat,('cats','base','y','w'))
    assert np.unique(y).size==2
    w=w*len(w)/w.sum();out={}
    def fit(X):
        return XGBClassifier(n_estimators=250,max_depth=5,learning_rate=.05,max_delta_step=1,
            subsample=.85,colsample_bytree=.9,reg_lambda=5,tree_method='hist',n_jobs=2,
            random_state=9331,eval_metric='logloss').fit(X,y,sample_weight=w)
    def design(cats,num):
        enc=OneHotEncoder(handle_unknown='ignore',min_frequency=3,dtype=np.float32).fit(cats)
        return enc,hstack([enc.transform(cats),csr_matrix(num)],format='csr')
    if C in needed:
        enc,X=design(cats,base);out[C]=(enc,fit(X));del X
    if raw_needed:
        enc,X=design(np.column_stack([cats,cat('rawcats')]),np.column_stack([base,cat('rawnum')]))
        if B in needed:out[B]=(enc,fit(X))
        if A in needed:
            Z=hstack([X,csr_matrix(cat('text'))],format='csr');out[A]=(enc,fit(Z));del Z
        del X
    return out,allc,total,audit

def predict_selected(d,models,tc,total):
    outs={m:[] for m in models}
    z=d['_fast_enrich'] if '_fast_enrich' in d else v7.enrich(d)
    for i in range(0,len(d['y']),100000):
        sl=slice(i,i+100000)
        base=np.column_stack([d['basic'][sl],v7.rarity(d,tc,total,sl),z[sl]])
        if C in models:
            enc,est=models[C];X=hstack([enc.transform(d['cats'][sl]),csr_matrix(base)],format='csr')
            outs[C].append(est.predict_proba(X)[:,1]);del X
        if A in models or B in models:
            enc=models[A if A in models else B][0]
            cats=np.column_stack([d['cats'][sl],d['raw_cats'][sl]])
            X=hstack([enc.transform(cats),csr_matrix(np.column_stack([base,d['raw_num'][sl]]))],format='csr')
            if B in models:outs[B].append(models[B][1].predict_proba(X)[:,1])
            if A in models:
                Z=hstack([X,csr_matrix(d['raw_text'][sl])],format='csr')
                outs[A].append(models[A][1].predict_proba(Z)[:,1]);del Z
            del X
    return {k:np.concatenate(v) for k,v in outs.items()}

def bins(d,scores,g):
    b=af.bins(d,scores[A],*g)
    b['raw_scores']=np.column_stack([b['raw_scores'][:,0],
        v10.rolling_max(b['left'],b['right'],scores[B]),
        v10.rolling_max(b['left'],b['right'],scores[C])])
    return b

def nonpositive(b):
    return b['fresh']&(b['pos'][b['right']]==b['pos'][b['left']])

def refs_by_name(bs,values,val):
    refs=[np.sort(values[n][nonpositive(bs[n])]) for n in val if nonpositive(bs[n]).any()]
    if not refs:raise ValueError('No validation fresh nonpositive windows')
    return refs

def rank(x,refs):return -np.log10(v10.tail_fraction(x,refs))

def candidates_rank(ranks,policy):
    raw=np.column_stack([ranks[A],ranks[STRUCT],ranks[SPARSE]])
    if policy==SECONDARY:raw[:,1:]-=PENALTY
    return raw.max(axis=1)

def calibrate(sets,val,test,g):
    bs={n:sets[n][g] for n in val+[test]}
    out={n:{} for n in bs};audit=[]
    for j,(m,p) in enumerate(zip(MODELS,(A,STRUCT,SPARSE))):
        vals={n:bs[n]['raw_scores'][:,j] for n in bs};refs=refs_by_name(bs,vals,val)
        for n in bs:out[n][p]=rank(vals[n],refs)
        audit.append(dict(width=g[0],hop=g[1],policy=p,calibration='base',model=m,
                          validation_scenarios=';'.join(val),reference_sizes=';'.join(str(len(x)) for x in refs),
                          reference_windows=sum(map(len,refs)),tail_sha=TAIL_SHA))
    for p in (PRIMARY,SECONDARY):
        vals={n:candidates_rank(out[n],p) for n in bs}
        refs=refs_by_name(bs,vals,val)
        for n in bs:out[n][p]=rank(vals[n],refs)
        audit.append(dict(width=g[0],hop=g[1],policy=p,calibration='joint_max',model=';'.join(MODELS),
                          validation_scenarios=';'.join(val),reference_sizes=';'.join(str(len(x)) for x in refs),
                          reference_windows=sum(map(len,refs)),tail_sha=TAIL_SHA))
    return out,audit

def select_matched(sets,ranks,val,policy,budget,anchor,cache):
    g=(anchor['width'],anchor['hop']);cd=anchor['cooldown']
    bs=[sets[n][g] for n in val];ss=[ranks[n][g][policy] for n in val]
    cand=sorted(set(v9.candidates(bs,ss,budget))|{anchor['threshold']})
    best=None
    for th in cand:
        k=(policy,g,th,cd)
        if k not in cache:cache[k]=[v9.evaluate(b,s,th,cd,0)[0] for b,s in zip(bs,ss)]
        ms=cache[k];r,f=v5.pool(ms);worst=max(m['fa_per_h'] for m in ms)
        em=sum(m['emitted'] for m in ms);fa=sum(m['false_alerts'] for m in ms)
        prec=(em-fa)/em if em else 1.0 # validation feasibility only; reported test precision stays None
        if worst>budget+1e-9 or prec<v9.PRECISION-1e-9:continue
        rr=np.array([m['recall'] for m in ms])
        key=(-(rr.mean()-.25*rr.std()),-r,f,-prec,-th)
        if best is None or key<best[0]:best=(key,th,r,f,worst,prec,em)
    assert best is not None
    _,th,r,f,worst,prec,em=best
    return dict(width=g[0],hop=g[1],cooldown=cd,threshold=th,validation_recall=r,validation_fa=f,
                validation_worst_fa=worst,validation_precision=prec),dict(policy=policy,budget=budget,
                width=g[0],hop=g[1],cooldown=cd,selected_threshold=th,validation_emitted=int(em),candidate_count=len(cand),
                candidates=';'.join(map(str,cand)))

def sweep(data,event_scores,test,seed):
    train,val=split(data,test);names=val+[test];tim={}
    t=time.perf_counter()
    sets={n:{g:bins(data[n],event_scores[n],g) for g in GRIDS} for n in names}
    tim['window_build_s']=time.perf_counter()-t;t=time.perf_counter()
    ranks={n:{} for n in names};audit=[]
    for g in GRIDS:
        r,a=calibrate(sets,val,test,g);audit+=a
        for n in names:ranks[n][g]=r[n]
    tim['rank_calibration_s']=time.perf_counter()-t
    rows=[];details=[];thresholds=[];contribution=[];cache={};anchors={};chosen={};emitted={};ts=te=0.
    # All thresholds for all policies selected on validation before ANY test evaluation.
    for p in POLICIES:
        for budget in BUDGETS:
            t=time.perf_counter()
            if p==A:
                cfg=v9.select(sets,ranks,val,p,budget,cache);anchors[budget]=cfg
                g=(cfg['width'],cfg['hop'])
                cand=v9.candidates([sets[n][g] for n in val],[ranks[n][g][p] for n in val],budget)
                vm=[v9.evaluate(sets[n][g],ranks[n][g][p],cfg['threshold'],cfg['cooldown'],0)[0] for n in val]
                record=dict(policy=p,budget=budget,width=g[0],hop=g[1],cooldown=cfg['cooldown'],
                            selected_threshold=cfg['threshold'],validation_emitted=int(sum(m['emitted'] for m in vm)),
                            candidate_count=len(cand),candidates=';'.join(map(str,cand)))
            else:cfg,record=select_matched(sets,ranks,val,p,budget,anchors[budget],cache)
            thresholds.append(record);chosen[p,budget]=cfg;ts+=time.perf_counter()-t
    for p in POLICIES:
        for budget in BUDGETS:
            t=time.perf_counter();cfg=chosen[p,budget];g=(cfg['width'],cfg['hop'])
            b=sets[test][g];s=ranks[test][g][p]
            met,ix=v9.evaluate(b,s,cfg['threshold'],cfg['cooldown'],0)
            dd=v9.detail(b,s,ix,cfg['threshold'],0,data[test]['stage_keys'])
            assert sum(x['detected'] for x in dd)==met['hits']
            assert met['pending_started']==met['reassessment_checks']==0
            assert cfg['validation_worst_fa']<=budget+1e-9 and cfg['validation_precision']>=v9.PRECISION-1e-9
            rows.append(dict(train=';'.join(train),validation=';'.join(val),policy=p,budget=budget,
                            test_feasible=bool(met['fa_per_h']<=budget+1e-9),score_kind=p,**cfg,**met))
            details.extend(dict(policy=p,budget=budget,**x) for x in dd)
            if p in (PRIMARY,SECONDARY):emitted[p,budget]=ix
            te+=time.perf_counter()-t
    # Post-hoc contribution summary only, never read by training/calibration/selection.
    for (p,budget),ix in emitted.items():
        g=(chosen[p,budget]['width'],chosen[p,budget]['hop']);b=sets[test][g]
        rr=ranks[test][g];x=np.column_stack([rr[A],rr[STRUCT],rr[SPARSE]])
        if p==SECONDARY:x[:,1:]-=PENALTY
        winner=x.argmax(1);ties=(x==x.max(1)[:,None]).sum(1)>1
        for j,m in enumerate(MODELS):
            contribution.append(dict(policy=p,budget=budget,width=g[0],hop=g[1],model=m,
                fresh_windows=int((b['fresh']&(winner==j)).sum()),emitted_windows=int((winner[ix]==j).sum()),
                fresh_tied_windows=int((b['fresh']&(winner==j)&ties).sum()),emitted_tied_windows=int(((winner[ix]==j)&ties[ix]).sum()),
                tie_resolution='A_then_B_then_C',diagnostic_only=True))
    tim.update(threshold_search_s=ts,test_evaluation_s=te)
    def pre(lst):return [dict(test=test,seed=seed,**r) for r in lst]
    return {k:pre(v) for k,v in [('rows',rows),('details',details),('calibration',audit),
             ('thresholds',thresholds),('contribution',contribution)]},tim
