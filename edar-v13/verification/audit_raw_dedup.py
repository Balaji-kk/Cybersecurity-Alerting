"""Audit only original raw-line counts and SHA-1 duplicates, not the detector.
Accept the frozen outer wrapper or the original public ait_ads.zip.
The byte-identical wrapper includes author CSV records; they are not required for this counting audit.
"""
import argparse, hashlib, io, zipfile, csv, sys
from pathlib import Path
EXPECTED={'fox':21,'harrison':8,'russellmitchell':34,'santos':10,'shaw':211,'wardbeck':267,'wheeler':17,'wilson':17}
def counts(z):
    results=[]
    for s in sorted(EXPECTED):
        # Deduplicate within each scenario, not across scenarios. Wazuh files contain forwarded Suricata JSON.
        seen=set()
        for typ in ('wazuh','aminer'):
            matches=[n for n in z.namelist() if n.endswith(f'{s}_{typ}.json')]
            assert len(matches)==1,(s,typ,matches)
            raw=duplicate=summary=0
            with z.open(matches[0]) as f:
                for line in f:
                    if typ=='wazuh' and b'The average number' in line:
                        summary+=1;continue
                    raw+=1
                    sha=hashlib.sha1(line).digest()
                    if sha in seen:duplicate+=1
                    else:seen.add(sha)
            assert duplicate==(EXPECTED[s] if typ=='aminer' else 0),(s,typ,duplicate)
            results.append(dict(scenario=s,raw_file_type=typ,raw_alerts=raw,duplicates_removed=duplicate,retained=raw-duplicate,summary_lines_skipped=summary))
    assert sum(r['raw_alerts'] for r in results)==2655821
    assert sum(r['duplicates_removed'] for r in results)==585
    assert sum(r['retained'] for r in results)==2655236
    assert sum(r['raw_alerts'] for r in results if r['raw_file_type']=='aminer')==55558
    return results
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',type=Path);ap.add_argument('--out',type=Path);a=ap.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        members=[n for n in z.namelist() if n.endswith('/ait_ads.zip')]
        if members:
            assert len(members)==1
            with zipfile.ZipFile(io.BytesIO(z.read(members[0]))) as inner:rows=counts(inner)
        else:rows=counts(z)
    f=a.out.open('w',newline='') if a.out else sys.stdout
    try:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    finally:
        if a.out:f.close()
    print('PASS: 2,655,821 raw, 585 AMiner duplicates, 2,655,236 retained.',file=sys.stderr)
if __name__=='__main__':main()
