"""Check reported output invariants only, no training/replay."""
from pathlib import Path
from collections import Counter
import csv, math
D=Path(__file__).resolve().parent
with (D/'sources/stage_details.csv').open(newline='') as f: rows=list(csv.DictReader(f))
assert len(rows)==9900
latencies=[]
reason_counts=Counter()
for r in rows:
    a,g,j,o=[r[k].lower()=='true' for k in ('available','window_available','detected','high_threshold_opportunity')]
    assert int(j)<=int(g)<=int(a),r
    assert not o or g,r
    expected='detected' if j else 'unavailable' if not a else 'window_deadline' if not g else 'below_threshold' if not o else 'decision_or_suppression'
    assert r['reason']==expected,r
    reason_counts[expected]+=1
    if j:
        latency=float(r['latency_s'])
        assert math.isfinite(latency) and 0<=latency<=900,r
        latencies.append(latency)
    else: assert not r['latency_s'].strip(),r
assert len(latencies)==6727 and (min(latencies),max(latencies))==(11.,891.)
print(f'PASS: {len(rows)} records, {len(latencies)} detections within [0,900] seconds; range [{min(latencies):g}, {max(latencies):g}]; no nested-set or reason violations.')
print(dict(reason_counts))
