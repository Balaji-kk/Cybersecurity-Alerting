"""Recompute policy-specific counts from the frozen results (no training/replay)."""
from collections import Counter
from pathlib import Path
import csv,json,hashlib
D=Path(__file__).resolve().parent
with (D/'sources/stage_details.csv').open(newline='') as f: rows=list(csv.DictReader(f))
with (D/'sources/fold_provenance.csv').open(newline='') as f: prov=list(csv.DictReader(f))
policies={'raw_semantic_stage_balanced':('semantic_anchor',220,47),
          'p0_anchor_preferred_fusion':('anchor_preferred_fusion',221,46)}
output=[]
for p,(label,hit,threshold) in policies.items():
    a=[r for r in rows if r['seed'] in ('9102','9103') and float(r['budget'])==1.0 and r['policy']==p]
    c=Counter(r['reason'] for r in a); s=[int(r['arrived_mapped_events_by_deadline']) for r in a if r['reason']=='below_threshold']
    assert len(a)==330 and len({(r['condition'],r['seed'],r['test']) for r in a})==48
    assert c=={'detected':hit,'unavailable':57,'window_deadline':2,'below_threshold':threshold,'decision_or_suppression':4},c
    assert sum(x<=5 for x in s)==37 and sum(x==1 for x in s)==28
    output.append(dict(policy=label,budget=1.0,replication_folds=48,mapped=len(a),detected=hit,misses=len(a)-hit,unavailable=57,window_deadline=2,below_threshold=threshold,decision_suppression=4,
        below_threshold_at_most_5=37,below_threshold_singletons=28,window_feasible=271,conditional_recovery=hit/271,target_80_hit_count=264,target_80_conditional_recovery=264/271,target_80_net_additional=264-hit))
for r in prov:
    if r['seed']=='9101':
        p=D/'pilot'/r['condition']/f"9101_{r['test']}.json"
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['checkpoint_sha']
assert sum(r['seed']=='9101' for r in prov)==24
print(json.dumps(output,indent=2))
print('PASS: policy-attributed miss counts and 24 pilot checkpoint hashes.')
