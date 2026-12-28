"""Paper-facing report: pilot, replay replication, pooled, seed-specific and matched controls."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import fusion_p0 as p
import run_p0 as old
import run_confirm as new
import matched_confirm as mc
import cache_fast as cf

HERE=Path(__file__).parent
SEEDS=(9101,9102,9103);NAMES=old.NAMES
KEY=['condition','test','seed','policy','budget'];FK=['condition','test','seed']
F=p.SECONDARY;A=p.A
CORE=('fusion_p0.py','anchor_fast.py','run_v5.py','run_v7.py','run_v9.py','run_v10.py','run_v11.py','prepare_raw_v11.py','run_p0.py')

def check_config(cfg,seed,cond):
    assert cfg['seed']==seed and cfg['condition']==cond and cfg['tail_sha']==p.TAIL_SHA
    assert cfg['models']==list(p.MODELS) and cfg['policies']==list(p.POLICIES) and cfg['budgets']==list(p.BUDGETS)
    assert cfg['geometry']==[list(g) for g in p.GRIDS]
    for k in CORE:assert cfg['code'][k]==cf.digest(HERE/k),('core code mismatch',cond,seed,k)
    files=('v11_anchor_reference.csv','v11_anchor_stage_reference.csv') if seed==9101 else ('v11_anchor_full_reference.csv','v11_anchor_full_stage_reference.csv')
    for k in files:assert cfg['references'][k]==cf.digest(HERE/k),('reference mismatch',k)
    assert cfg['version']==('v13-p0-fast-1' if seed==9101 else 'v13-precision-confirm-1')
    if seed!=9101:
        for k in ('matched_confirm.py','run_confirm.py','aggregate_confirm.py'):
            assert cfg['code'][k]==cf.digest(HERE/k),('continuation code mismatch',k)

def load(root,pilot):
    ref=pd.read_csv(HERE/'v11_anchor_full_reference.csv',dtype={'test':str})
    sr=pd.read_csv(HERE/'v11_anchor_full_stage_reference.csv',dtype={'test':str,'stage_id':str})
    C=[];D=[];P=[];Q=[];M=[];MD=[];MA=[];timing=[];provenance=[]
    base_config=None
    for seed in SEEDS:
        for cond in p.CONDITIONS:
            path=pilot/cond if seed==9101 else root/str(seed)/cond
            if not (path/'config.json').is_file():
                if seed==9101:raise FileNotFoundError('Missing pilot config: '+str(path))
                continue
            cfg=json.loads((path/'config.json').read_text());check_config(cfg,seed,cond)
            identity={k:cfg[k] for k in ('data','raw_manifest','packages')}
            if base_config is None:base_config=identity
            else:assert base_config==identity,'Data/raw features/package mismatch'
            for n in NAMES:
                file=path/f'{seed}_{n}.json'
                if not file.is_file():
                    if seed==9101:raise FileNotFoundError('Pilot incomplete: '+str(file))
                    continue
                res=json.loads(file.read_text())
                for suffix in ('_parity.csv','_stage_parity.csv'):
                    saved=pd.read_csv(path/(f'{seed}_{n}'+suffix));assert saved.all_match.eq(True).all()
                if seed==9101:
                    a,b=old.validate(res,n,cond,ref[ref.seed==seed],sr[sr.seed==seed])
                else:
                    new.SEED=seed;a,b=new.validate(res,n,cond,ref,sr)
                    M.append(pd.DataFrame(res['matched_rows']).assign(condition=cond))
                    MD.append(pd.DataFrame(res['matched_details']).assign(condition=cond))
                    MA.append(pd.DataFrame(res['matching_audit']).assign(condition=cond))
                assert a.all_match.all() and b.all_match.all()
                P.append(a);Q.append(b);C.append(pd.DataFrame(res['rows']).assign(condition=cond));D.append(pd.DataFrame(res['details']).assign(condition=cond))
                timing.append(pd.DataFrame(res['timing']).assign(condition=cond,source='imported_pilot' if seed==9101 else 'new_replay'))
                provenance.append(dict(condition=cond,test=n,seed=seed,source='imported_pilot' if seed==9101 else 'new_replay',checkpoint_sha=cf.digest(file)))
    merge=lambda v:pd.concat(v,ignore_index=True) if v else pd.DataFrame()
    C,D,P,Q,M,MD,MA,T=map(merge,(C,D,P,Q,M,MD,MA,timing))
    prov=pd.DataFrame.from_records(provenance)
    assert not C.duplicated(KEY).any() and not D.duplicated(KEY+['stage_id']).any()
    assert not prov.duplicated(FK).any()
    assert C.groupby(FK).size().eq(20).all()
    assert len(P)==4*len(prov) and len(Q)==len(D[D.policy==A])
    assert (C.hits+C.miss_unavailable+C.miss_bin_deadline+C.miss_policy==C.mapped_stages).all()
    return C,D,P,Q,M,MD,MA,T,prov

def summarize(x):
    n=x.mapped_stages.sum();e=x.emitted.sum();fa=x.false_alerts.sum();h=x.hours.sum()
    return dict(folds=len(x),hits=int(x.hits.sum()),mapped_stages=int(n),recall=x.hits.sum()/n,
        recall_5m=x.hits_5m.sum()/n,all_stage_recall=x.hits.sum()/x.all_stages.sum(),
        evidence_precision=(e-fa)/e if e else np.nan,fa_per_h=fa/h,
        false_alerts=int(fa),emitted=int(e),strict_fa_per_h=x.strict_false_alerts.sum()/h,
        worst_test_fa=x.fa_per_h.max(),test_budget_violations=int((x.fa_per_h>x.budget+1e-9).sum()),
        physical_ceiling=x.available.sum()/n,window_ceiling=x.grid_available.sum()/n,
        miss_unavailable=int(x.miss_unavailable.sum()),miss_bin_deadline=int(x.miss_bin_deadline.sum()),miss_policy=int(x.miss_policy.sum()))

def paired(x,y,dx,dy,rng):
    z=x.merge(y,on=FK,suffixes=('_a','_b'),validate='one_to_one')
    assert len(z)==len(x)==len(y)>0 and (z.mapped_stages_a==z.mapped_stages_b).all() and np.allclose(z.hours_a,z.hours_b)
    q=dx.merge(dy,on=FK+['stage_id'],suffixes=('_a','_b'),validate='one_to_one')
    assert len(q)==len(dx)==len(dy)==z.mapped_stages_a.sum()
    assert (q.available_a==q.available_b).all() and (q.arrived_mapped_events_by_deadline_a==q.arrived_mapped_events_by_deadline_b).all()
    z['dh']=z.hits_a-z.hits_b;z['df']=z.false_alerts_a-z.false_alerts_b
    cols=['dh','mapped_stages_a','df','hours_a','false_alerts_a','emitted_a','false_alerts_b','emitted_b']
    v=z.groupby('test')[cols].sum().to_numpy(float);a=v.sum(0);b=v[rng.integers(len(v),size=(10000,len(v)))].sum(1)
    ok=(b[:,5]>0)&(b[:,7]>0);pp=b[ok,6]/b[ok,7]-b[ok,4]/b[ok,5]
    lo=lambda x:np.quantile(x,.025) if len(x) else np.nan
    hi=lambda x:np.quantile(x,.975) if len(x) else np.nan
    rr=b[:,0]/b[:,1];ff=b[:,2]/b[:,3];valid=b[:,6]>0;ratio=1-b[valid,4]/b[valid,6]
    common=q.detected_a&q.detected_b
    gained=q.detected_a&~q.detected_b;lost=~q.detected_a&q.detected_b
    assert int(gained.sum()-lost.sum())==a[0]
    res=dict(folds=len(z),scenario_clusters=len(v),observations=int(a[1]),bootstrap_draws=10000,
        recall_delta=a[0]/a[1],recall_lo=lo(rr),recall_hi=hi(rr),
        fa_delta=a[2]/a[3],fa_lo=lo(ff),fa_hi=hi(ff),
        fa_reduction=1-a[4]/a[6] if a[6]>0 else np.nan,fa_reduction_lo=lo(ratio),fa_reduction_hi=hi(ratio),
        evidence_precision_delta=a[6]/a[7]-a[4]/a[5] if a[5]>0 and a[7]>0 else np.nan,
        precision_lo=lo(pp),precision_hi=hi(pp),valid_precision_draws=int(ok.sum()),valid_rate_ratio_draws=int(valid.sum()),
        rescued=int(gained.sum()),lost=int(lost.sum()),net=int(a[0]),common_hits=int(common.sum()),
        paired_latency_delta_s=(q.loc[common,'latency_s_a'].astype(float)-q.loc[common,'latency_s_b'].astype(float)).median())
    q['rescued']=gained;q['lost']=lost;q['net']=gained.astype(int)-lost.astype(int)
    q['volume']=pd.cut(q.arrived_mapped_events_by_deadline_b,[-1,0,1,5,25,100,np.inf],labels=['0','1','2-5','6-25','26-100','101+'])
    q['stage_type']=q.stage_id.str.split(':').str[-1]
    return res,q

def report(root,pilot):
    C,D,P,Q,M,MD,MA,T,prov=load(root,pilot)
    expected={(c,n,s) for c in p.CONDITIONS for n in NAMES for s in SEEDS}
    observed=set(map(tuple,prov[FK].to_numpy()))
    full=observed==expected
    replication=observed&{(c,n,s) for c,n,s in expected if s!=9101}
    replicate_complete=len(replication)==48
    print(f'{len(observed)}/72 folds ({len(replication)}/48 new); metric parity {len(P)}/{len(P)}, stage parity {len(Q)}/{len(Q)}; complete={full}')
    rng=np.random.default_rng(20261220);summ=[];ci=[];pairs=[];slices=[];matchsumm=[]
    scopes=[('pilot',[9101]),('replication',[9102,9103]),('pooled',[9101,9102,9103])]+[(str(s),[s]) for s in SEEDS]
    for scope,seeds in scopes:
        x=C[C.seed.isin(seeds)];d=D[D.seed.isin(seeds)]
        if x.empty:continue
        complete=len(x[FK].drop_duplicates())==24*len(seeds)
        for cond,g in [('all',x)]+list(x.groupby('condition')):
            for (k,b),a in g.groupby(['policy','budget']):
                sd=d[(d.policy==k)&(d.budget==b)]
                if cond!='all':sd=sd[sd.condition==cond]
                summ.append(dict(scope=scope,complete=complete,condition=cond,policy=k,budget=b,**summarize(a),
                    median_detected_latency_s=sd.latency_s.astype(float).median()))
        # All four matched nominal budgets + two frozen practical headline contrasts.
        # The cross-budget contrast was chosen from pilot: report replication separately.
        comparisons=[(k,b,A,b,'same_nominal_budget') for k in p.POLICIES if k!=A for b in p.BUDGETS]
        comparisons.append((F,1.,A,.1,'frozen_high_precision_vs_strict_anchor'))
        for k,b,l,bb,kind in comparisons:
            a=x[(x.policy==k)&(x.budget==b)];base=x[(x.policy==l)&(x.budget==bb)]
            da=d[(d.policy==k)&(d.budget==b)];db=d[(d.policy==l)&(d.budget==bb)]
            m,q=paired(a,base,da,db,rng)
            rec=dict(scope=scope,complete=complete,comparison=kind,candidate=k,candidate_budget=b,control=l,control_budget=bb,**m)
            ci.append(rec)
            if k==F and b==1. and scope in ('pilot','replication','pooled'):
                pairs.append(q.assign(scope=scope,comparison=kind))
                for by in ('volume','stage_type','condition','seed','test'):
                    v=q.groupby(by,observed=True).agg(observations=('stage_id','size'),rescued=('rescued','sum'),lost=('lost','sum'),net=('net','sum')).reset_index().rename(columns={by:'slice'})
                    slices.append(v.assign(scope=scope,comparison=kind,slice_type=by))
        # Additional threshold matching and release ablations only for the new seeds.
        if scope not in ('replication','9102','9103') or not len(M):continue
        mx=M[M.seed.isin(seeds)];md=MD[MD.seed.isin(seeds)];ma=MA[MA.seed.isin(seeds)]
        for k in mc.ALL:
            a=mx[mx.comparison==k];attempt=ma[ma.comparison==k]
            if len(attempt)==0:continue
            if a.empty:
                matchsumm.append(dict(scope=scope,comparison=k,eligible_folds=0,attempted_folds=len(attempt),complete=False));continue
            # Freeze paired subset by validation feasibility, not held-out success.
            target=x[(x.policy==F)&(x.budget==1.)].merge(a[FK],on=FK,validate='one_to_one')
            da=d[(d.policy==F)&(d.budget==1.)].merge(a[FK],on=FK,validate='many_to_one')
            db=md[md.comparison==k]
            m,q=paired(target,a,da,db,rng)
            tg=summarize(target);control=summarize(a)
            matchsumm.append(dict(scope=scope,comparison=k,eligible_folds=len(a),attempted_folds=len(attempt),
                complete=len(a)==len(attempt)==24*len([s for s in seeds if s!=9101]),**{'fusion_'+z:v for z,v in tg.items()},
                **{'control_'+z:v for z,v in control.items()},**m))
    S=pd.DataFrame(summ);CI=pd.DataFrame(ci);MT=pd.DataFrame(matchsumm)
    # Descriptive held-out Pareto frontier, NOT used to select or claim confirmatory superiority.
    A0=S[S.condition=='all'].copy()
    frontier=[]
    for scope,g in A0.groupby('scope'):
        for i,r in g.iterrows():
            q=g[(g.recall>=r.recall-1e-12)&(g.evidence_precision>=r.evidence_precision-1e-12)&(g.fa_per_h<=r.fa_per_h+1e-12)]
            dominate=q[(q.recall>r.recall+1e-12)|(q.evidence_precision>r.evidence_precision+1e-12)|(q.fa_per_h<r.fa_per_h-1e-12)]
            frontier.append(dict(**r.to_dict(),nondominated=bool(dominate.empty)))
    tables=dict(combined=C,stage_details=D,control_parity=P,stage_parity=Q,fold_provenance=prov,timing=T,
        paper_operating_points=S,paired_cluster_bootstrap=CI,paired_stage_delta=pd.concat(pairs,ignore_index=True),
        stage_delta_slices=pd.concat(slices,ignore_index=True),descriptive_pareto_frontier=pd.DataFrame(frontier),
        matched_results=M,matched_stage_details=MD,matching_audit=MA,matched_comparisons=MT)
    for name,d in tables.items():d.to_csv(root/(name+'.csv'),index=False)
    status=dict(pilot_complete=True,replication_complete=replicate_complete,full_complete=full,folds=len(observed),
        new_folds=len(replication),benchmark_rows=len(C),metric_parity=len(P),stage_parity=len(Q),independent_scenario_clusters=8)
    (root/'completion_status.json').write_text(json.dumps(status,indent=2))
    if full:assert len(C)==1440 and len(P)==288 and len(Q)==1980
    # Paper plots: descriptive observed operating points. Show seed replication separately.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        display_names={p.A:'V11 semantic',p.STRUCT:'Structured',p.SPARSE:'Sparse',p.PRIMARY:'Max fusion',p.SECONDARY:'Anchor-preferred'}
        fig,axes=plt.subplots(1,2,figsize=(12,5.3),sharey=True)
        for ax,scope in zip(axes,['pilot','replication']):
            g=A0[A0.scope==scope]
            for k,z in g.groupby('policy'):
                ax.scatter(z.fa_per_h,z.recall*100,label=display_names[k],s=40)
                for r in z.itertuples():ax.annotate(f'{r.budget:g}',(r.fa_per_h,r.recall*100),xytext=(4,4),textcoords='offset points',fontsize=7)
            ax.set_title(scope+(' (incomplete)' if not g.empty and not g.complete.all() else ''))
            ax.set_xlabel('False alerts per hour');ax.grid(alpha=.2)
        axes[0].set_ylabel('Mapped-stage recall (%)')
        axes[0].legend(fontsize=8,loc='best');fig.tight_layout();fig.savefig(root/'recall_vs_false_alert_rate.pdf',bbox_inches='tight');fig.savefig(root/'recall_vs_false_alert_rate.png',dpi=200,bbox_inches='tight');plt.close(fig)
    except ImportError as e:print('Optional figure not generated:',e)
    print(S[(S.scope=='replication')&(S.condition=='all')&(S.budget.isin([.1,1.]))][['policy','budget','folds','hits','mapped_stages','recall','evidence_precision','fa_per_h']].to_string(index=False))
    if not replicate_complete:print('Incomplete replay replication; do not promote partial results to full validation.')
    return status

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--pilot',required=True);a=ap.parse_args()
    report(Path(a.root),Path(a.pilot))
