"""Post hoc scenario bootstrap for the scored EADD intervention study.
Run from the eadd-intervention directory: python bootstrap_intervals.py
Standard library only. Added after results were seen (not part of PROTOCOL.md)."""
import glob, json, random

rows = {}
for f in glob.glob("results/scored/*/*/*.json"):
    if f.endswith("config.json"):
        continue
    for r in json.load(open(f))["rows"]:
        rows[r["test"], r["seed"], r["condition"], r["arm"]] = r

folds = sorted({k[:3] for k in rows})
assert len(folds) == 48
names = sorted({f[0] for f in folds})

def row(fold, arm):
    if arm == "validation_guided":
        arm, = [a for a in ("baseline", "half_delay", "half_hop", "higher_budget")
                if rows[fold + (a,)]["validation_selected"]]
    return rows[fold + (arm,)]

def recall(arm, sample):
    z = [row(f, arm) for n in sample for f in folds if f[0] == n]
    return 100 * sum(r["hits"] for r in z) / sum(r["mapped_stages"] for r in z)

random.seed(20261228)
for arm in ("half_delay", "validation_guided"):
    d = []
    for _ in range(10000):
        s = [random.choice(names) for _ in names]
        d.append(recall(arm, s) - recall("baseline", s))
    d.sort()
    print(f"{arm} - baseline: {recall(arm, names) - recall('baseline', names):.2f} "
          f"points, 95% interval [{d[249]:.2f}, {d[9749]:.2f}]")
