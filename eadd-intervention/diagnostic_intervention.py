"""Exact replay-arrival and relaxed window eligibility intervention; no model fitting."""
import argparse, hashlib, json, math, platform
from pathlib import Path
import numpy as np
import pandas as pd

SOURCES=['wazuh','suricata','aminer']
SEEDS=(9104,9105)
HIST=(9102,9103)
CONDITIONS=('independent','correlated','outage')
GEOMETRIES=((300,30),(900,60))
ANCHOR='raw_semantic_stage_balanced'
DEADLINE=900

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def arrivals(d,seed,condition):
    # Exact frozen run_v5.replay draw order; only change delay before ceil.
    event=d.event_time.to_numpy(float)
    src=pd.Categorical(d.source,categories=SOURCES).codes
    assert (src>=0).all()
    rng=np.random.default_rng(seed)
    keep=rng.random(len(d))>=.1
    delay=rng.exponential(900*np.array([.5,1,2])[src])
    if condition=='correlated':
        _,bins=np.unique(np.floor((event-event.min())/600),return_inverse=True)
        delay*=np.where(rng.random(bins.max()+1)<.1,4.,2/3)[bins]
    elif condition=='outage':
        start=rng.uniform(event.min(),max(event.min(),event.max()-1800));chosen=rng.integers(0,3)
        keep &= ~((src==chosen)&(event>=start)&(event<start+1800))
    return event,keep,delay

def state(event,keep,delay,first,stage,hop,scale):
    a=np.ceil(event+scale*delay).astype('int64')
    # Earliest fresh candidate strictly after the record's arrival.
    # All fresh and timer ticks lie on the same grid. W>=H, so the record
    # necessarily lies in [t-W,t) at its own next fresh tick. No timer
    # tick can be earlier than this next grid point; this exactly tests
    # the relaxed feasible set for these geometries.
    tick=(a//hop+1)*hop
    rows=[]
    for sid,tau in first.items():
        m=keep&(stage==sid)
        available=m&(a<=tau+DEADLINE)
        grid=available&(tick>=tau)&(tick<=tau+DEADLINE)
        # Event timestamps are >= first positive event, so negative latency
        # is impossible. Assert rather than quietly relax that assumption.
        assert not (m&(a<tau)).any(),sid
        count=int(available.sum())
        rows.append(dict(stage_id=sid,available=bool(count),window_available=bool(grid.any()),
                         arrived_mapped_events_by_deadline=count,
                         first_eligible_tick_latency_s=float(tick[grid].min()-tau) if grid.any() else None,
                         category='feasible' if grid.any() else 'window_deadline' if count else 'evidence_unavailable'))
    return rows

def main(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    inputs=Path(args.inputs);archive=Path(args.archive)
    ident=json.loads((inputs/'experiment_identity.json').read_text())
    for name,h in ident['data'].items():
        assert digest(inputs/'normalized'/name)==h,name
    data=pd.read_parquet(inputs/'normalized/alerts.parquet',columns=['alert_id','scenario','event_time','source'])
    labels=pd.read_parquet(inputs/'normalized/labels.parquet',columns=['alert_id','label_status','stage_id'])
    assert data.alert_id.is_unique and labels.alert_id.is_unique
    df=data.merge(labels,on='alert_id',validate='one_to_one',how='left')
    assert len(df)==len(data)==len(labels) and df.label_status.notna().all()
    stages=pd.read_parquet(inputs/'normalized/stages.parquet')
    assert len(stages)==79 and stages.first_positive_time.notna().sum()==55
    controls=pd.read_csv(archive/'combined.csv')
    controls=controls[(controls.policy==ANCHOR)&(controls.budget==.1)&controls.seed.isin(HIST)]
    ref=pd.read_csv(archive/'stage_details.csv')
    ref=ref[(ref.policy==ANCHOR)&(ref.budget==.1)&ref.seed.isin(HIST)]
    rows=[];parity=[]
    for j,(name,g) in enumerate(df.groupby('scenario',sort=True)):
        d=g.sort_values(['event_time','alert_id']).reset_index(drop=True)
        first=stages[(stages.scenario==name)&stages.first_positive_time.notna()].set_index('stage_id').first_positive_time.to_dict()
        first=dict(sorted(first.items()))
        mapped=d.stage_id.where(d.label_status.eq('known_positive'),'').fillna('').to_numpy()
        for seed in (*HIST,*SEEDS):
            for condition in CONDITIONS:
                ev,keep,delay=arrivals(d,seed+j*10000,condition)
                ix=np.isin(mapped,list(first))
                ev,keep,delay,stage=ev[ix],keep[ix],delay[ix],mapped[ix]
                if seed in HIST:
                    ctl=controls[(controls.test==name)&(controls.seed==seed)&(controls.condition==condition)]
                    assert len(ctl)==1
                    hop=int(ctl.iloc[0].hop)
                    observed=state(ev,keep,delay,first,stage,hop,1.)
                    for r in observed:parity.append(dict(test=name,seed=seed,condition=condition,hop=hop,**r))
                else:
                    for width,hop in GEOMETRIES:
                        for arm,scale,actual_hop in [('baseline',1.,hop),('half_delay',.5,hop),('half_hop',1.,hop//2)]:
                            for r in state(ev,keep,delay,first,stage,actual_hop,scale):
                                rows.append(dict(test=name,seed=seed,condition=condition,width=width,reference_hop=hop,hop=actual_hop,arm=arm,**r))
        print('Completed',name,flush=True)
    p=pd.DataFrame(parity);keys=['test','seed','condition','stage_id']
    compare=p.merge(ref[keys+['available','window_available','arrived_mapped_events_by_deadline']],on=keys,suffixes=('_replay','_archived'),validate='one_to_one')
    assert len(p)==len(ref)==len(compare)==330
    for c in ['available','window_available','arrived_mapped_events_by_deadline']:
        compare[c+'_match']=compare[c+'_replay']==compare[c+'_archived']
    matchcols=[c for c in compare if c.endswith('_match')]
    compare['all_match']=compare[matchcols].all(axis=1)
    compare.to_csv(out/'historical_parity.csv',index=False)
    assert compare.all_match.all(),compare.loc[~compare.all_match].to_string()
    print('Historical stage parity',len(compare),'/',len(compare),flush=True)
    x=pd.DataFrame(rows); x.to_csv(out/'stage_interventions.csv',index=False)
    assert len(x)==330*2*3
    summary=[]
    grouping=[('all',x)]+list(x.groupby('condition'))
    for cond,sub in grouping:
        for (width,hop,arm),g in sub.groupby(['width','reference_hop','arm']):
            n=len(g);a=int(g.available.sum());w=int(g.window_available.sum())
            summary.append(dict(condition=cond,width=width,reference_hop=hop,arm=arm,observations=n,available=a,feasible=w,unavailable=n-a,window_deadline=a-w,relaxed_ceiling=w/n,median_first_eligible_tick_s=g.first_eligible_tick_latency_s.median()))
    s=pd.DataFrame(summary);s.to_csv(out/'eligibility_summary.csv',index=False)
    transitions=[]
    k=['test','seed','condition','stage_id','width','reference_hop']
    b=x[x.arm=='baseline']
    for arm in ('half_delay','half_hop'):
        q=b.merge(x[x.arm==arm],on=k,suffixes=('_before','_after'),validate='one_to_one')
        assert (q.available_after>=q.available_before).all() and (q.window_available_after>=q.window_available_before).all()
        if arm=='half_hop':assert (q.available_after==q.available_before).all()
        q['intervention']=arm
        transitions.append(q[k+['intervention','category_before','category_after','available_before','available_after','window_available_before','window_available_after','first_eligible_tick_latency_s_before','first_eligible_tick_latency_s_after']])
    tr=pd.concat(transitions,ignore_index=True);tr.to_csv(out/'paired_eligibility_transitions.csv',index=False)
    t=tr.groupby(['width','reference_hop','intervention','category_before','category_after']).size().rename('count').reset_index()
    t.to_csv(out/'paired_transition_summary.csv',index=False)
    # Historical H3, exact outcomes (not new experiments).
    allc=pd.read_csv(archive/'combined.csv')
    allst=pd.read_csv(archive/'stage_details.csv')
    hist=allc[(allc.seed.isin(HIST))&allc.policy.isin([ANCHOR,'p0_anchor_preferred_fusion'])]
    hs=allst[(allst.seed.isin(HIST))&allst.policy.isin([ANCHOR,'p0_anchor_preferred_fusion'])]
    hrows=[]
    for (policy,budget),g in hist.groupby(['policy','budget']):
        z=hs[(hs.policy==policy)&(hs.budget==budget)]
        z0=hs[(hs.policy==policy)&(hs.budget==.1)]
        pair=z0.merge(z,on=keys,suffixes=('_base','_arm'),validate='one_to_one')
        g0=hist[(hist.policy==policy)&(hist.budget==.1)]
        cfg=g0.merge(g,on=['test','seed','condition'],suffixes=('_base','_arm'),validate='one_to_one')
        hrows.append(dict(policy=policy,budget=budget,folds=len(g),n=int(g.mapped_stages.sum()),hits=int(g.hits.sum()),precision=1-g.false_alerts.sum()/g.emitted.sum(),fa_per_h=g.false_alerts.sum()/g.hours.sum(),false_releases=int(g.false_alerts.sum()),below_threshold=int((z.reason=='below_threshold').sum()),rescued=int((~pair.detected_base&pair.detected_arm).sum()),lost=int((pair.detected_base&~pair.detected_arm).sum()),geometry_or_cooldown_changed_folds=int(((cfg.width_base!=cfg.width_arm)|(cfg.hop_base!=cfg.hop_arm)|(cfg.cooldown_base!=cfg.cooldown_arm)).sum())))
    pd.DataFrame(hrows).to_csv(out/'historical_budget_sweep.csv',index=False)
    (out/'identity.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,data=ident['data'],script_sha256=digest(__file__),seeds=SEEDS,conditions=CONDITIONS,deadline=DEADLINE),indent=2))
    print(s[s.condition=='all'].to_string(index=False));print(pd.DataFrame(hrows).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',required=True);p.add_argument('--archive',required=True);p.add_argument('--out',required=True)
    main(p.parse_args())
