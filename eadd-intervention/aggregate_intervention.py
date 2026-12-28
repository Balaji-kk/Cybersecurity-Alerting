"""Aggregate only complete, matched fold checkpoints; never mix partial arms."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd

def main(a):
    root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    r=[];d=[];f=[]
    for path in sorted(root.glob('*/*/*.json')):
        if path.name=='config.json':continue
        z=json.loads(path.read_text())
        assert {x['arm'] for x in z['rows']}=={'baseline','half_delay','half_hop','higher_budget'}
        assert len(z['rows'])==4
        assert len(z['details'])==sum(x['mapped_stages'] for x in z['rows'])
        r.extend(z['rows']);d.extend(z['details'])
        row=z['rows'][0]
        f.append(dict(seed=row['seed'],condition=row['condition'],test=row['test'],seconds=z['seconds'],validation_recommended=z['selected'],**{f'validation_{k}':v for k,v in z['validation_miss_counts'].items()}))
    if not r: print('No scored checkpoints yet');return
    R=pd.DataFrame(r);D=pd.DataFrame(d);F=pd.DataFrame(f)
    keys=['seed','condition','test']
    assert not R.duplicated(keys+['arm']).any() and not D.duplicated(keys+['arm','stage_id']).any()
    R.to_csv(out/'scored_fold_results.csv',index=False);D.to_csv(out/'scored_stage_details.csv',index=False);F.to_csv(out/'scored_fold_progress.csv',index=False)
    # Join independent exact eligibility check for every completed new seed fold.
    elig=out/'stage_interventions.csv'
    if elig.exists():
        E=pd.read_csv(elig)
        cfg=R[R.arm=='baseline'][keys+['width','hop']].rename(columns={'hop':'reference_hop'})
        Z=D.merge(cfg,on=keys,validate='many_to_one')
        sel=Z[Z.arm!='higher_budget']
        comp=sel.merge(E,on=keys+['stage_id','width','reference_hop','arm'],suffixes=('_scored','_diagnostic'),validate='one_to_one')
        assert len(comp)==len(sel)
        for c in ['available','window_available','arrived_mapped_events_by_deadline']:
            assert (comp[c+'_scored']==comp[c+'_diagnostic']).all(),c
    # Evaluate the validation-selected arm on the held-out observations, not the post-hoc best.
    chosen=R.loc[R.validation_selected,keys+['arm']]
    assert len(chosen)==len(F)
    rr=R.merge(chosen,on=keys+['arm'],validate='one_to_one').assign(arm='validation_guided')
    dd=D.merge(chosen,on=keys+['arm'],validate='many_to_one').assign(arm='validation_guided')
    R=pd.concat([R,rr],ignore_index=True);D=pd.concat([D,dd],ignore_index=True)
    summary=[];pairs=[];trans=[]
    grp=[('all',R)]+list(R.groupby('condition'))
    for cond,g in grp:
        b=D[D.arm=='baseline'];b=b if cond=='all' else b[b.condition==cond]
        for arm,x in g.groupby('arm'):
            q=D[D.arm==arm];q=q if cond=='all' else q[q.condition==cond]
            c=q.reason.value_counts()
            match=b.merge(q,on=keys+['stage_id'],suffixes=('_before','_after'),validate='one_to_one')
            assert len(match)==len(q)==len(b)
            rescued=int((~match.detected_before&match.detected_after).sum());lost=int((match.detected_before&~match.detected_after).sum())
            jointly=match[match.detected_before&match.detected_after]
            delta=(jointly.latency_s_after-jointly.latency_s_before).dropna()
            summary.append(dict(condition=cond,arm=arm,folds=len(x),mapped_stages=int(x.mapped_stages.sum()),detected=int(x.hits.sum()),recall=x.hits.sum()/x.mapped_stages.sum(),recall_5m=x.hits_5m.sum()/x.mapped_stages.sum(),precision=1-x.false_alerts.sum()/x.emitted.sum() if x.emitted.sum() else np.nan,false_alerts=int(x.false_alerts.sum()),strict_false_alerts=int(x.strict_false_alerts.sum()),unknown_releases=int(x.false_alerts.sum()-x.strict_false_alerts.sum()),fa_per_h=x.false_alerts.sum()/x.hours.sum(),test_budget_violations=int((x.fa_per_h>x.budget+1e-9).sum()),miss_unavailable=int(c.get('unavailable',0)),miss_window=int(c.get('window_deadline',0)),miss_below_threshold=int(c.get('below_threshold',0)),miss_policy=int(c.get('decision_or_suppression',0)),rescued=rescued,lost=lost,net=rescued-lost,joint_hits=len(jointly),median_paired_latency_delta_s=delta.median() if len(delta) else np.nan))
            if cond=='all':
                match['arm']=arm;pairs.append(match)
                counts=match.groupby(['reason_before','reason_after']).size().rename('n').reset_index().assign(arm=arm)
                trans.append(counts)
    S=pd.DataFrame(summary);S.to_csv(out/'scored_summary.csv',index=False)
    pd.concat(pairs).to_csv(out/'scored_paired_stage_changes.csv',index=False)
    pd.concat(trans).to_csv(out/'scored_reason_transitions.csv',index=False)
    status=dict(completed_folds=len(F),expected_folds=48,completed_mapped_stage_observations=int(R[R.arm=='baseline'].mapped_stages.sum()),expected_mapped_stage_observations=330,complete=len(F)==48,scored_seeds=sorted(F.seed.unique().tolist()),conditions=sorted(F.condition.unique().tolist()))
    (out/'scored_status.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2));print(S[S.condition=='all'].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);main(p.parse_args())
