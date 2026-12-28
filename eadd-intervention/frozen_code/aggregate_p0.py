"""Strict pilot-only offline aggregation and paired eight-scenario bootstrap."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import fusion_p0 as p
from run_p0 import NAMES,SEED,KEY,SK,TABLES

def aggregate(root,fixture=False):
    root=Path(root);frames={k:[] for k in TABLES};pa=[];pb=[]
    for c in p.CONDITIONS:
        directory=root/c
        for n in NAMES:
            f=directory/f'{SEED}_{n}.json'
            if not f.is_file():continue
            job=json.loads(f.read_text())
            for k in frames:frames[k].append(pd.DataFrame(job[k]).assign(condition=c))
            for dest,suffix in ((pa,'_parity.csv'),(pb,'_stage_parity.csv')):
                file=directory/(f'{SEED}_{n}'+suffix)
                assert file.is_file(),f'Missing parity {file}'
                dest.append(pd.read_csv(file,dtype={'test':str,'stage_id':str}))
    assert frames['rows'],'No complete folds'
    tab={k:pd.concat(v,ignore_index=True) for k,v in frames.items()}
    C=tab['rows'];D=tab['details'];P=pd.concat(pa,ignore_index=True);Q=pd.concat(pb,ignore_index=True)
    assert not C.duplicated(KEY).any() and not D.duplicated(SK).any()
    assert not P.duplicated(KEY).any() and not Q.duplicated(SK).any()
    assert P.all_match.eq(True).all() and Q.all_match.eq(True).all()
    for df,actual,keys in [(P,C[C.policy==p.A],KEY),(Q,D[D.policy==p.A],SK)]:
        z=df[keys].merge(actual[keys],on=keys,how='outer',indicator=True,validate='one_to_one')
        assert z._merge.eq('both').all()
    folds=C[['condition','test','seed']].drop_duplicates()
    complete=len(folds)==24 and set(map(tuple,folds.to_numpy()))=={(c,n,SEED) for c in p.CONDITIONS for n in NAMES}
    assert C.groupby(['condition','test','seed']).size().eq(20).all()
    assert (C.validation_worst_fa<=C.budget+1e-9).all() and (C.validation_precision>=.85-1e-9).all()
    z=D.groupby(KEY).detected.agg(['sum','count']).reset_index().merge(C,on=KEY,validate='one_to_one')
    assert len(z)==len(C) and (z['sum']==z.hits).all() and (z['count']==z.mapped_stages).all()
    D['stage_type']=D.stage_id.str.split(':').str[-1]
    D['evidence_group']=pd.cut(D.arrived_mapped_events_by_deadline,[-1,0,1,5,25,100,np.inf],labels=['0','1','2-5','6-25','26-100','101+'])
    def summarize(g,sd):
        n=g.mapped_stages.sum();h=g.hits.sum();em=g.emitted.sum();fa=g.false_alerts.sum();hours=g.hours.sum()
        return dict(folds=len(g),hits=h,mapped_stages=n,recall=h/n,recall_5m=g.hits_5m.sum()/n,
            all_stage_recall=h/g.all_stages.sum(),emitted=em,false_alerts=fa,evidence_precision=(em-fa)/em if em else np.nan,
            fa_per_h=fa/hours,strict_fa_per_h=g.strict_false_alerts.sum()/hours,
            max_test_fa_per_h=g.fa_per_h.max(),test_budget_violations=int((~g.test_feasible).sum()),
            median_detected_latency_s=sd.latency_s.astype(float).median(),
            availability_ceiling=g.available.sum()/n,window_ceiling=g.grid_available.sum()/n,
            miss_unavailable=g.miss_unavailable.sum(),miss_bin_deadline=g.miss_bin_deadline.sum(),miss_policy=g.miss_policy.sum())
    summary=[]
    for cond,g in [('all',C)]+list(C.groupby('condition')):
        for (policy,budget),x in g.groupby(['policy','budget']):
            sd=D[(D.policy==policy)&(D.budget==budget)]
            if cond!='all':sd=sd[sd.condition==cond]
            summary.append(dict(condition=cond,policy=policy,budget=budget,**summarize(x,sd)))
    S=pd.DataFrame(summary)
    FKEY=['condition','test','seed','budget','stage_id']
    base=D[D.policy==p.A]
    j=D[D.policy!=p.A].merge(base.drop(columns=['policy']),on=FKEY,suffixes=('','_anchor'),validate='many_to_one')
    assert len(j)==len(D)-len(base)
    for k in ['arrived_mapped_events_by_deadline','available','window_available','stage_type','evidence_group']:
        assert j[k].eq(j[k+'_anchor']).all(),k
    j['rescued']=j.detected&~j.detected_anchor;j['lost']=~j.detected&j.detected_anchor
    j['net']=j.rescued.astype(int)-j.lost.astype(int)
    j['common_hit']=j.detected&j.detected_anchor
    j['latency_delta_s']=j.latency_s.astype(float)-j.latency_s_anchor.astype(float)
    j['original_below_threshold_rescued']=j.rescued&j.reason_anchor.eq('below_threshold')
    j['original_suppression_rescued']=j.rescued&j.reason_anchor.eq('decision_or_suppression')
    def delta(cols):
        return j.groupby(['policy','budget']+cols,observed=True).agg(
            observations=('detected','size'),anchor_hits=('detected_anchor','sum'),hits=('detected','sum'),
            rescued=('rescued','sum'),lost=('lost','sum'),net=('net','sum'),
            original_below_threshold_rescued=('original_below_threshold_rescued','sum'),
            original_suppression_rescued=('original_suppression_rescued','sum'),
            common_hits=('common_hit','sum'),paired_median_latency_delta_s=('latency_delta_s','median')).reset_index()
    delta_all=delta([])
    assert (delta_all.hits-delta_all.anchor_hits==delta_all.net).all()
    rng=np.random.default_rng(20261220);boot=[]
    for (policy,budget),x in C[C.policy!=p.A].groupby(['policy','budget']):
        base_c=C[(C.policy==p.A)&(C.budget==budget)]
        z=x.merge(base_c,on=['condition','test','seed','budget'],suffixes=('','_anchor'),validate='one_to_one')
        assert len(z)==len(x)==len(base_c) and (z.mapped_stages==z.mapped_stages_anchor).all() and np.allclose(z.hours,z.hours_anchor)
        z['dh']=z.hits-z.hits_anchor;z['df']=z.false_alerts-z.false_alerts_anchor
        v=z.groupby('test')[['dh','mapped_stages','df','hours','false_alerts','emitted','false_alerts_anchor','emitted_anchor']].sum().to_numpy()
        a=v.sum(axis=0);b=v[rng.integers(len(v),size=(10000,len(v)))].sum(axis=1)
        rr=b[:,0]/b[:,1];ff=b[:,2]/b[:,3];ok=(b[:,5]>0)&(b[:,7]>0)
        pp=b[ok,6]/b[ok,7]-b[ok,4]/b[ok,5]
        lo=lambda a:float(np.quantile(a,.025)) if len(a) else np.nan
        hi=lambda a:float(np.quantile(a,.975)) if len(a) else np.nan
        boot.append(dict(policy=policy,budget=budget,comparison=policy+' minus '+p.A,clusters=len(v),draws=10000,
            recall_difference=a[0]/a[1],recall_lo=lo(rr),recall_hi=hi(rr),fa_difference=a[2]/a[3],fa_lo=lo(ff),fa_hi=hi(ff),
            precision_difference=a[6]/a[7]-a[4]/a[5] if a[5] and a[7] else np.nan,precision_lo=lo(pp),precision_hi=hi(pp),
            valid_precision_draws=int(ok.sum()),exploratory=True))
    CI=pd.DataFrame(boot).merge(delta_all,on=['policy','budget'],validate='one_to_one')
    G=S[S.condition=='all'].copy()
    G=G.merge(G[G.policy==p.A][['budget','hits','recall','evidence_precision','fa_per_h']].rename(columns={
        'hits':'anchor_hits','recall':'anchor_recall','evidence_precision':'anchor_precision','fa_per_h':'anchor_fa'}),on='budget',validate='many_to_one')
    G['net_hits']=G.hits-G.anchor_hits;G['pilot_complete']=complete;G['anchor_parity']=True
    G['precision_met']=G.evidence_precision>=G.anchor_precision-1e-12
    G['rate_met']=G.fa_per_h<=G.anchor_fa+1e-12
    G['recall_nonregression']=G.hits>=G.anchor_hits
    G['frontier_improvement']=complete&G.precision_met&G.rate_met&(G.net_hits>0)
    G['primary_target']=complete&(G.policy==p.PRIMARY)&(G.budget==1.)&(G.hits>=132)&(G.mapped_stages==165)&G.precision_met&G.rate_met
    G['strict_target']=complete&(G.policy==p.PRIMARY)&(G.budget==.1)&(G.hits>=117)&(G.mapped_stages==165)&G.precision_met&G.rate_met
    if complete and not fixture:
        assert len(C)==480 and len(P)==96 and len(Q)==660
        idx=G[G.policy==p.A].set_index('budget')
        assert idx.loc[1.,'hits']==122 and idx.loc[.1,'hits']==117 and (idx.mapped_stages==165).all()
    failure=D.groupby(['policy','budget','reason']).size().rename('count').reset_index()
    volume=D.groupby(['policy','budget','evidence_group'],observed=True).detected.agg(['sum','count']).reset_index()
    stype=D.groupby(['policy','budget','stage_type']).detected.agg(['sum','count']).reset_index()
    profiles=[]
    for c,n,_ in folds.itertuples(index=False,name=None):
        f=root/c/f'profile_{SEED}_{n}.json'
        if f.exists():profiles.append(dict(condition=c,**json.loads(f.read_text())))
    T=tab['timing'].copy()
    if profiles:
        sync=pd.DataFrame(profiles)[['condition','test','seed','archive_sync_s']]
        T=T.merge(sync,on=['condition','test','seed'],how='left',validate='one_to_one')
    phases=[k for k in T if k.endswith('_s') and k!='fold_seconds']
    timing=pd.DataFrame([dict(phase=k,seconds=T[k].sum()) for k in phases]);timing['fraction']=timing.seconds/timing.seconds.sum() if timing.seconds.sum() else np.nan
    if tab['training'].empty:tab['training']=pd.DataFrame(columns=['condition','test','seed','scenario','models','rows','positive','available_positive'])
    if tab['cache'].empty:tab['cache']=pd.DataFrame(columns=['condition','test','seed','scenario','model','cache_hit'])
    tables={name:tab[k] for k,name in TABLES.items()}
    tables.update(combined=C,stage_details=D,historical_v11_control_parity=P,historical_v11_stage_parity=Q,summary=S,
        accuracy_gate=G,paired_stage_delta=j,stage_delta_by_volume=delta(['evidence_group']),stage_delta_by_type=delta(['stage_type']),
        stage_delta_by_condition=delta(['condition']),stage_delta_by_scenario=delta(['test']),paired_cluster_bootstrap=CI,
        failure_breakdown=failure,evidence_volume_breakdown=volume,stage_type_breakdown=stype,
        fast_stage_timing_summary=timing)
    for name,df in tables.items():df.to_csv(root/(name+'.csv'),index=False)
    print(f'{len(folds)}/24 folds, {len(C)} result rows; exact V11 aggregate parity {len(P)}/{len(P)}, stage parity {len(Q)}/{len(Q)}; pilot complete={complete}',flush=True)
    print(G[G.budget.isin([.1,1.])][['policy','budget','hits','mapped_stages','recall','evidence_precision','fa_per_h','net_hits','frontier_improvement','primary_target','strict_target']].to_string(index=False))
    if not complete:print('PARTIAL results: no pilot acceptance gate can pass.')
    return G
if __name__=='__main__':aggregate(sys.argv[1])
