"""Target-aware Decision Complementarity Audit (DCA), for frozen credited sets."""
from fractions import Fraction

import pandas as pd


def audit_sets(mapped, anchor, alternatives, fusion, target=Fraction(4, 5)):
    """Sets of aligned, deadline-credited observation IDs. No prospective tuning."""
    k, a, f = set(mapped), set(anchor), set(fusion)
    u = a.union(*(set(s) for s in alternatives))
    if not (a <= k and u <= k and f <= k):
        raise ValueError("credited observations must lie in the mapped set")
    if not k or not 0 <= target <= 1:
        raise ValueError("nonempty mapped set and target in [0, 1] required")
    target = Fraction(target)
    # Account for complementary gains, missed complements, anchor losses and fusion-only gains.
    g = len(u-a)
    r = len((u-a)&f)
    l = len(a-f)
    e = len(f-u)
    m = len((u-a)-f)
    h = (target.numerator*len(k)+target.denominator-1)//target.denominator
    gap = max(0,h-len(a))
    delta = len(f)-len(a)
    assert g == r+m and delta == r+e-l
    assert len(u)-len(f) == m+l-e
    return dict(mapped=len(k), anchor=len(a), standalone_union=len(u), fusion=len(f),
                available_complements=g, converted_complements=r, unconverted_complements=m,
                anchor_losses=l, outside_union_gains=e, net_stage_delta=delta,
                conversion=r/g if g else None, anchor_retention=(len(a)-l)/len(a) if a else None,
                target_hits=h, anchor_target_gap=gap, residual_target_gap=max(0,h-len(f)),
                union_target_shortfall=max(0,h-len(u)),
                target_gap_coverage=min(g,gap)/gap if gap else None)


def derive(d, f, policies, keys, budgets, out):
    """Derive audit for each fixed cohort, budget, and fusion policy."""
    anchor,*others=policies
    alternatives=others[:2]
    rows=[]
    for cohort,seeds in [('pilot',[9101]),('replication',[9102,9103])]:
        for budget in budgets:
            x=d[d.seed.isin(seeds)&d.budget.eq(budget)].pivot(index=keys,columns='policy',values='detected')
            assert set(x.columns)==set(policies) and not x.isna().any().any()
            assert x.isin([0,1,False,True]).all().all()
            ids=set(x.index)
            credited={p:set(x.index[x[p].astype(bool)]) for p in policies}
            z=f[f.seed.isin(seeds)&f.budget.eq(budget)]
            a=z[z.policy.eq(anchor)]
            for policy in others[2:]:
                y=z[z.policy.eq(policy)]
                assert set(zip(a.test,a.condition,a.seed))==set(zip(y.test,y.condition,y.seed))
                assert len(a)==len(y) and a.hours.sum()==y.hours.sum()
                v=audit_sets(ids,credited[anchor],[credited[p] for p in alternatives],credited[policy])
                assert (v['anchor'],v['fusion'])==(int(a.hits.sum()),int(y.hits.sum()))
                delta_false=int(y.false_alerts.sum()-a.false_alerts.sum())
                rows.append(dict(cohort=cohort,budget=budget,policy=policy,**v,
                                 delta_conservative_false=delta_false,
                                 delta_fa_h=delta_false/a.hours.sum(),
                                 delta_false_per_net_gain=(delta_false/v['net_stage_delta']
                                     if v['net_stage_delta']>0 else None)))
    pd.DataFrame(rows).to_csv(out/'decision_complementarity_audit.csv',index=False)


def self_test():
    # Empty complement pool, anchor losses, and a fusion-only rescue are explicit.
    z=audit_sets(range(6),{0,1},[{1,2,3}],{0,2,4})
    assert (z['available_complements'],z['converted_complements'],z['unconverted_complements'],
            z['anchor_losses'],z['outside_union_gains'],z['net_stage_delta'])==(2,1,1,1,1,1)
    assert z['target_hits']==5 and z['union_target_shortfall']==1
    z=audit_sets(range(2),{0,1},[{0}],{0,1})
    assert z['conversion'] is None and z['target_gap_coverage'] is None
    z=audit_sets(range(2),set(),[{0}],{1})
    assert z['anchor_retention'] is None and z['outside_union_gains']==1
