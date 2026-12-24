"""Deterministic descriptive reanalysis of the published EDAR V13 verification archive.

No model fitting, threshold search, replay, or new simulation. All outcomes are
loaded from the frozen verification archive. Run:
  python derive_archived_results.py --archive /path/to/verification --out derived
"""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
parser=argparse.ArgumentParser()
parser.add_argument('--archive',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args(); root=args.archive; out=args.out; out.mkdir(parents=True,exist_ok=True)
S=root/'sources'
D=pd.read_csv(S/'stage_details.csv')
F=pd.read_csv(S/'combined.csv')
P=pd.read_csv(S/'paper_operating_points.csv')
M=pd.read_csv(S/'matched_results.csv')
A='raw_semantic_stage_balanced'; B='structured_only_matched'; C='sparse_only_matched'; U='p0_max_fusion'; G='p0_anchor_preferred_fusion'
POL=[A,B,C,U,G]; LABEL=dict(zip(POL,['Semantic A','Structured B','Sparse C','Max fusion','Anchor-preferred']))
MODELS=[A,'raw_structured_stage_balanced','sparse_stage_balanced']
assert len(D)==9900 and len(F)==1440
assert not D.duplicated(['test','condition','seed','budget','stage_id','policy']).any()
assert not F.duplicated(['test','condition','seed','budget','policy']).any()
r=F[F.seed.isin([9102,9103])]; assert len(r)==960
budgets=[.1,.387,.5,1.]
k=['test','condition','seed','stage_id']
def pivot(d,b):
 x=d[d.budget==b].pivot(index=k,columns='policy',values='detected')
 assert set(x.columns)==set(POL) and not x.isna().any().any()
 return x.astype(bool).sort_index()
rows=[]; changes=[]; paired=[]; complement=[]
for scope,seeds in [('pilot',[9101]),('replication',[9102,9103])]:
 d=D[D.seed.isin(seeds)]; base=pivot(d,.1)
 for budget in budgets:
  x=pivot(d,budget); a,b,c,u,g=[x[p] for p in POL]; s=a|b|c
  assert len(x)==(165 if scope=='pilot' else 330)
  rows.append(dict(scope=scope,budget=budget,n=len(x),anchor=int(a.sum()),structured=int(b.sum()),sparse=int(c.sum()),
    union=int(s.sum()),additional_union_vs_A=int((s&~a).sum()),max_fusion=int(u.sum()),anchor_preferred=int(g.sum()),
    max_outside_union=int((u&~s).sum()),preferred_outside_union=int((g&~s).sum()),
    union_missed_max=int((s&~u).sum()),union_missed_preferred=int((s&~g).sum()),fusion_disagreement=int((u!=g).sum())))
  for p in POL:
   y=x[p]; old=base[p]
   changes.append(dict(scope=scope,budget=budget,policy=p,gained_vs_strict=int((y&~old).sum()),lost_vs_strict=int((old&~y).sum())))
   paired.append(dict(scope=scope,budget=budget,policy=p,rescued=int((y&~a).sum()),lost=int((a&~y).sum()),common=int((a&y).sum())))
  for idx in x.index[s&~a]:
   complement.append(dict(scope=scope,budget=budget,**dict(zip(k,idx)),structured=bool(b.loc[idx]),sparse=bool(c.loc[idx]),max_fusion=bool(u.loc[idx]),anchor_preferred=bool(g.loc[idx])))
pd.DataFrame(rows).to_csv(out/'stage_set_overlap.csv',index=False)
pd.DataFrame(changes).to_csv(out/'budget_stage_changes.csv',index=False)
pd.DataFrame(paired).to_csv(out/'paired_stage_overlap.csv',index=False)
pd.DataFrame(complement).to_csv(out/'complementary_stage_observations.csv',index=False)
from decision_complementarity import derive, self_test
self_test()
derive(D,F,POL,k,budgets,out)
# Report conditional groups and their aggregate exposure; do not average per-fold precisions.
def pooled(z):
 n=z.mapped_stages.sum(); h=z.hits.sum(); E=z.emitted.sum(); T=z.hours.sum(); f=z.false_alerts.sum(); strict=z.strict_false_alerts.sum()
 return dict(folds=len(z),hits=int(h),mapped=int(n),recall=h/n,precision=(E-f)/E if E else np.nan,
      fa_h=f/T,hours=T,emitted=int(E),conservative_false=int(f),strict_false=int(strict),unknown_false=int(f-strict),
      violations=int((z.fa_per_h>z.budget+1e-9).sum()),worst_fa=z.fa_per_h.max())
groups=[]
for by in ['condition','test']:
 for (group,p,b),z in r.groupby([by,'policy','budget']):
  groups.append(dict(group_type=by,group=group,policy=p,budget=b,**pooled(z)))
pd.DataFrame(groups).to_csv(out/'replication_subgroups.csv',index=False)
trans=[]
for (p,b),z in r.groupby(['policy','budget']):
 assert len(z)==48
 trans.append(dict(policy=p,budget=b,**pooled(z),worst_validation_fa=z.validation_worst_fa.max(),
   minimum_validation_precision=z.validation_precision.min(),
   test_above_own_validation_max=int((z.fa_per_h>z.validation_worst_fa+1e-9).sum()),
   test_above_own_pooled_validation=int((z.fa_per_h>z.validation_fa+1e-9).sum())))
pd.DataFrame(trans).to_csv(out/'validation_transfer.csv',index=False)
# Original development-only model attribution: winners before joint recalibration,
# not causal contributions or a routing signal. Tied rows use frozen A/B/C order.
con=[]
for f in sorted((root/'pilot').rglob('9101_*.json')):
 j=json.loads(f.read_text());con.extend(j['contribution'])
assert len(con)==24*2*4*3 and all(c['diagnostic_only'] for c in con)
co=pd.DataFrame(con).groupby(['policy','budget','model'],as_index=False)[['fresh_windows','emitted_windows','fresh_tied_windows','emitted_tied_windows']].sum()
for (p,b),z in co.groupby(['policy','budget']):
 y=F[(F.seed==9101)&(F.policy==p)&(F.budget==b)]
 assert z.emitted_windows.sum()==y.emitted.sum()
co['fresh_share']=co.fresh_windows/co.groupby(['policy','budget']).fresh_windows.transform('sum')
co['emitted_share']=co.emitted_windows/co.groupby(['policy','budget']).emitted_windows.transform('sum')
co.to_csv(out/'pilot_winner_attribution.csv',index=False)
modes=[]
for mode,name in [('fusion_fixed_wait_matched','Fixed wait'),('fusion_reassess_matched','Bounded reassessment')]:
 z=M[(M.comparison==mode)&M.feasible]
 assert len(z)==48
 modes.append(dict(mode=name,**pooled(z),**{k:int(z[k].sum()) for k in ['pending_started','reassessment_checks','pending_expired','immediate_releases','deferred_releases']}))
z=r[(r.policy==G)&(r.budget==1)]
modes.insert(0,dict(mode='Immediate',**pooled(z),**{k:int(z[k].sum()) for k in ['pending_started','reassessment_checks','pending_expired','immediate_releases','deferred_releases']}))
pd.DataFrame(modes).to_csv(out/'release_dynamics.csv',index=False)
# Plot true archived operating points. Lines are visual guides over validation budgets,
# not interpolated performance or test-tuned operating curves.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':170})
colors=['#174b78','#7c5b9a','#688f77','#cf812d','#ac3f49']; markers=['o','s','^','D','P']
fig,axes=plt.subplots(1,2,figsize=(9.3,4.2))
q=P[(P.scope=='replication')&(P.condition=='all')]
for p,col,marker in zip(POL,colors,markers):
 z=q[q.policy==p].sort_values('budget')
 for ax,var in zip(axes,['recall','evidence_precision']):
  ax.plot(z.fa_per_h,z[var]*100,label=LABEL[p],color=col,marker=marker,lw=1.5,ms=5)
  ax.scatter(z.fa_per_h.iloc[0],z[var].iloc[0]*100,color=col,marker=marker,s=90,facecolors='none',linewidths=1.3)
axes[0].set_title('Mapped-stage recall');axes[1].set_title('Evidence precision')
for ax in axes:
 ax.set_xlabel('Conservative false releases / hour');ax.set_ylabel('%');ax.grid(alpha=.2);ax.set_xlim(.012,.114)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=9)
fig.subplots_adjust(bottom=.27,wspace=.32,left=.08,right=.98,top=.92)
fig.savefig(out/'operating_points.png',dpi=240,bbox_inches='tight');plt.close(fig)
# Pilot-to-replication contrast, equal nominal validation budget.
fig,axes=plt.subplots(1,3,figsize=(9.2,3.2))
scopes=['pilot','9102','9103','replication']; labels=['Pilot','Seed 9102','Seed 9103','Both seeds']
q=P[(P.condition=='all')&(P.budget==1)]
for ax,var,title,mult in zip(axes,['recall','evidence_precision','fa_per_h'],['Recall (pp)','Precision (pp)','False releases / h'],[100,100,1]):
 vals=[]
 for sc in scopes:
  zz=q[q.scope==sc].set_index('policy');vals.append((zz.loc[G,var]-zz.loc[A,var])*mult)
 y=np.arange(4);ax.barh(y,vals,color=['#587da1' if v>=0 else '#b86c53' for v in vals])
 ax.set_yticks(y,labels if ax is axes[0] else ['']*4);ax.invert_yaxis();ax.axvline(0,color='#444',lw=.8);ax.set_title(title)
 ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
fig.suptitle('Anchor-preferred fusion minus semantic anchor, B = 1.0',fontsize=11)
fig.tight_layout();fig.savefig(out/'pilot_replication_contrast.png',dpi=240,bbox_inches='tight');plt.close(fig)
# Win shares are within one policy's emitted/fresh ticks, not share of correctly detected stages.
fig,ax=plt.subplots(figsize=(8.1,2.5)); z=co[co.budget==1]
labs=['Max: all fresh','Max: emitted','Preferred: all fresh','Preferred: emitted']
for j,model in enumerate(MODELS):
 vals=[];left=[]
 for p in [U,G]:
  row=z[(z.policy==p)&(z.model==model)].iloc[0]
  vals.extend([row.fresh_share*100,row.emitted_share*100])
  before=z[(z.policy==p)&(z.model.isin(MODELS[:j]))]
  left.extend([before.fresh_share.sum()*100,before.emitted_share.sum()*100])
 ax.barh(labs,vals,left=left,color=colors[j],label=['A: semantic','B: structured','C: sparse'][j])
ax.invert_yaxis();ax.set_xlim(0,100);ax.xaxis.set_major_formatter(PercentFormatter(100));ax.set_xlabel('Share of ticks assigned to winning view (pilot only)')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.3),ncol=3,frameon=False)
fig.tight_layout();fig.savefig(out/'pilot_winner_share.png',dpi=240,bbox_inches='tight');plt.close(fig)
print('Derived archived descriptive tables and 3 figures:',out)
