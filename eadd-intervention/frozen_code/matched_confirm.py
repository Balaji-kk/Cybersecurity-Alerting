"""Frozen validation-only matched controls and release-policy ablations.
No new learner. Absolute test matching is NEVER imposed by reading test outcomes.
"""
import time
import numpy as np
import fusion_p0 as p
import run_v9 as v9
import run_v5 as v5
A=p.A; F=p.SECONDARY
MATCH=('anchor_recall_matched','anchor_rate_matched','anchor_precision_matched')
RELEASE=('fusion_fixed_wait_matched','fusion_reassess_matched')
ALL=MATCH+RELEASE

def validation_stats(bs,ss,th,cd,mode):
    ms=[v9.evaluate(b,s,th,cd,mode)[0] for b,s in zip(bs,ss)]
    r,f=v5.pool(ms);em=sum(m['emitted'] for m in ms);fa=sum(m['false_alerts'] for m in ms)
    prec=(em-fa)/em if em else None
    rr=np.array([m['recall'] for m in ms])
    return dict(threshold=float(th),validation_recall=r,validation_fa=f,
                validation_worst_fa=max(m['fa_per_h'] for m in ms),validation_precision=prec,
                validation_emitted=int(em),objective=float(rr.mean()-.25*rr.std()))

def choose(records,kind,target):
    # Match only validation outcomes. No-alert is feasible for the FA constraint
    # but cannot satisfy a precision match (undefined precision).
    eps=1e-9
    usable=[r for r in records if r['validation_worst_fa']<=1+eps and
            (r['validation_precision'] is None or r['validation_precision']>=v9.PRECISION-eps)]
    def prec(r):return r['validation_precision'] if r['validation_precision'] is not None else -1.
    if kind=='anchor_recall_matched':
        valid=[r for r in usable if r['validation_recall']>=target['validation_recall']-eps]
        key=lambda r:(r['validation_fa'],-prec(r),-r['validation_recall'],-r['threshold'])
    elif kind=='anchor_rate_matched':
        valid=[r for r in usable if r['validation_fa']<=target['validation_fa']+eps]
        key=lambda r:(-r['validation_recall'],r['validation_fa'],-prec(r),-r['threshold'])
    elif kind=='anchor_precision_matched':
        valid=[r for r in usable if r['validation_precision'] is not None and
               r['validation_precision']>=target['validation_precision']-eps]
        key=lambda r:(-r['validation_recall'],r['validation_fa'],-prec(r),-r['threshold'])
    else:
        valid=usable
        # Same original validation objective and tie breaks; no-alert precision
        # convention 1 only for the original selector, not precision reporting.
        key=lambda r:(-r['objective'],-r['validation_recall'],r['validation_fa'],
                      -(1. if r['validation_precision'] is None else r['validation_precision']),-r['threshold'])
    return min(valid,key=key) if valid else None

def evaluate_matched(data,es,test,seed,res):
    t=time.perf_counter();_,val=p.split(data,test);names=val+[test]
    target=next(r for r in res['rows'] if r['policy']==F and r['budget']==1.)
    target_emitted=next(r['validation_emitted'] for r in res['thresholds'] if r['policy']==F and r['budget']==1.)
    g=(target['width'],target['hop']);cd=target['cooldown']
    # Reconstruct identical windows/ranks using cached scores, no new model fit.
    sets={n:{g:p.bins(data[n],es[n],g)} for n in names}
    ranks,_=p.calibrate(sets,val,test,g)
    bs=[sets[n][g] for n in val]
    # Union of frozen candidate generator at four nominal budgets, plus the
    # original selected anchor and fusion thresholds. All validation-only.
    original=[r['threshold'] for r in res['rows'] if r['policy']==A and (r['width'],r['hop'])==g]
    val_a=[ranks[n][A] for n in val]
    ts=sorted({*original,target['threshold'],*(x for b in p.BUDGETS for x in v9.candidates(bs,val_a,b))})
    stats=[validation_stats(bs,val_a,x,cd,0) for x in ts]
    configurations={k:((None if k=='anchor_precision_matched' and not target_emitted else choose(stats,k,target)),A,0,len(ts)) for k in MATCH}
    fs=[ranks[n][F] for n in val]
    ft=sorted(set(v9.candidates(bs,fs,1.))|{target['threshold']})
    for k,mode in zip(RELEASE,(1,2)):
        configs=[validation_stats(bs,fs,x,cd,mode) for x in ft]
        configurations[k]=(choose(configs,k,target),F,mode,len(ft))
    # All five selections fixed before held-out evaluation.
    rows=[];details=[];audit=[];b=sets[test][g]
    for k,(cfg,score,mode,ncand) in configurations.items():
        pre=dict(test=test,seed=seed,comparison=k,score_kind=score,mode=mode,budget=1.,
                 width=g[0],hop=g[1],cooldown=cd,feasible=cfg is not None,
                 target_validation_recall=target['validation_recall'],target_validation_fa=target['validation_fa'],
                 target_validation_precision=target['validation_precision'] if target_emitted else None,
                 target_validation_emitted=target_emitted,candidate_count=ncand)
        audit.append(dict(**pre,**(cfg or {})))
        if cfg is None:continue
        metric,ix=v9.evaluate(b,ranks[test][score],cfg['threshold'],cd,mode)
        dd=v9.detail(b,ranks[test][score],ix,cfg['threshold'],mode,data[test]['stage_keys'])
        assert sum(x['detected'] for x in dd)==metric['hits']
        rows.append(dict(**pre,**cfg,**metric))
        details.extend(dict(test=test,seed=seed,comparison=k,**x) for x in dd)
    return dict(matched_rows=rows,matched_details=details,matching_audit=audit),time.perf_counter()-t
