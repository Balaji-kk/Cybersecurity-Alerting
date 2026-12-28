"""Single exact V11 semantic stage-balanced classifier; other models are not fitted."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import run_v7 as v7
import run_v9 as v9
import run_v10 as v10
def fit_anchor(train):
    # Identical rows, weights, base design and tree hyperparameters to V9.
    rng=np.random.default_rng(9331)
    tc=[(d['_fast_counts'] if '_fast_counts' in d else v7.token_counts(d)) for d in train];total=sum(len(d['y']) for d in train)
    allc=pd.concat(tc).groupby(level=0).sum();blocks=[];audit=[]
    for i,d in enumerate(train):
        ix,raw_w=v7.samples(d,rng)
        if not len(ix):continue
        other=allc.subtract(tc[i],fill_value=0).clip(lower=0)
        base=np.column_stack([d['basic'][ix],v7.rarity(d,other,total-len(d['y']),ix),(d['_fast_enrich'] if '_fast_enrich' in d else v7.enrich(d))[ix]])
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
    Z=hstack([X,csr_matrix(txt)],format='csr');del X,txt
    d=fit(Z,w1)
    return enc,d,allc,total,audit

def predict_anchor(d,m):
    enc,e,tc,total,_=m;z=d['_fast_enrich'] if '_fast_enrich' in d else v7.enrich(d);outs=[]
    for i in range(0,len(d['y']),100000):
        sl=slice(i,i+100000)
        structured=np.column_stack([d['basic'][sl],v7.rarity(d,tc,total,sl),z[sl],d['raw_num'][sl]])
        cats=np.column_stack([d['cats'][sl],d['raw_cats'][sl]])
        X=hstack([enc.transform(cats),csr_matrix(structured)],format='csr')
        Z=hstack([X,csr_matrix(d['raw_text'][sl])],format='csr')
        outs.append(e.predict_proba(Z)[:,1])
    return np.concatenate(outs)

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
           raw_scores=v10.rolling_max(left,right,scores)[:,None],
           pos=np.r_[0,np.cumsum(d['y'],dtype=np.int64)],unk=np.r_[0,np.cumsum(d['unknown'],dtype=np.int64)],
           raw=raw_ix,sid=d['stage'][raw_ix])
    b['grid']=v7.credited(b,np.arange(len(time)),dedup=False)[0];return b

