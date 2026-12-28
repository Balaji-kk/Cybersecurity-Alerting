"""Exact provenance-based recovery of observable alert fields.
Original AIT JSON rows and author time/host/category values verify the existing
normalized rows. Author event/time labels, identifiers, hostnames, paths, IPs,
timestamps and free-text payloads are NEVER written as features.
"""
import argparse, csv, hashlib, io, json, math, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import orjson

SCENARIOS=('fox','harrison','russellmitchell','santos','shaw','wardbeck','wheeler','wilson')
RAW_CAT=('vendor_rule','decoder','decoder_parent','program','network_protocol',
         'application_protocol','network_action','vendor_signature','http_method',
         'audit_type','audit_program','aminer_component_type')
RAW_NUM=('raw_severity','rule_frequency','rule_group_count','src_port_bucket','dst_port_bucket',
         'flow_packets_in','flow_packets_out','flow_bytes_in','flow_bytes_out',
         'http_status_class','http_length','log_lines_count','atom_path_count',
         'atom_value_count','missing_char_count','aminer_critical_value','aminer_probability_threshold',
         'aminer_confidence','aminer_confidence_factor','aminer_frequency','aminer_expected_frequency',
         'aminer_window_size','aminer_score_max','aminer_score_count')
# Generic operations vocabulary, not attack/stage labels or dataset identities.
LEXICON={
 'lifecycle_stop':r'\b(?:stop(?:ped|ping)?|terminat(?:ed|ion|ing)|deactivat(?:ed|ion|ing)|shutdown|shut down|inactive)\b',
 'lifecycle_start':r'\b(?:start(?:ed|ing)?|activat(?:ed|ion|ing)|restart(?:ed|ing)?|running|initializ(?:ed|ation|ing))\b',
 'service_process':r'\b(?:service|daemon|systemd|systemctl|process|unit|pid|job)\b',
 'authentication':r'\b(?:auth(?:entication|enticate|enticated)?|login|logon|password|credential|pam|sshd|sudo)\b',
 'session_account':r'\b(?:session|account|user|uid|euid|group|logout|logoff)\b',
 'access_denied':r'\b(?:denied|refused|forbidden|unauthorized|invalid|rejected|blocked|permission denied)\b',
 'success_state':r'\b(?:success(?:ful|fully)?|accepted|granted|allowed|completed|ok)\b',
 'failure_state':r'\b(?:fail(?:ed|ure|ing)?|error|exception|timeout|timed out|unreachable|abort(?:ed)?)\b',
 'privilege_context':r'\b(?:root|administrator|privilege|privileged|sudo|su|setuid|euid)\b',
 'network_context':r'\b(?:connect(?:ed|ion|ing)?|disconnect(?:ed|ion|ing)?|socket|tcp|udp|icmp|port|network)\b',
 'dns_context':r'\b(?:dns|query|resolver|nameserver|response|nxdomain|dnsmasq)\b',
 'http_context':r'\b(?:http|https|request|response|get|post|put|head|redirect|apache|nginx)\b',
 'file_context':r'\b(?:file|directory|path|open|read|write|delete|remove|permission|chmod|chown)\b',
 'execution_context':r'\b(?:exec(?:ute|uted|ution|ve)?|command|shell|bash|sh|script|spawn|fork)\b',
 'configuration_change':r'\b(?:config(?:uration)?|reload|update|change|modified|enable(?:d)?|disable(?:d)?)\b',
 'resource_context':r'\b(?:cpu|memory|disk|load|limit|usage|resource|capacity|threshold)\b',
 'monitoring_context':r'\b(?:alert|anomaly|warning|audit|monitor|detector|frequency|count)\b'
}
TEXT_NUM=('message_length','message_line_count','message_digit_fraction','message_token_count',*LEXICON.keys())
ALL_FEATURES=RAW_CAT+RAW_NUM+TEXT_NUM
LEX_RE=re.compile('|'.join('(?P<'+k+'>'+v+')' for k,v in LEXICON.items()),re.I)
TOKEN=re.compile(r'[A-Za-z0-9_.-]{1,64}\Z')
PROGRAMS={'systemd','systemctl','service','sshd','ssh','sudo','su','bash','sh','zsh','dash','cron','crond',
          'apache2','apache','httpd','nginx','dnsmasq','named','auditd','audit','rsyslogd','syslog','logstash',
          'python','python2','python3','perl','ruby','php','php-fpm','curl','wget','openvpn','iptables',
          'ufw','dbus','dbus-daemon','polkitd','login','passwd','usermod','useradd','groupadd','chown','chmod',
          'mount','umount','kernel','systemd-logind','systemd-journald','systemd-resolved','systemd-networkd',
          'systemd-timesyncd','systemd-udevd','systemd-tmpfiles','systemd-user-sessions','dockerd','containerd',
          'apt','apt-get','dpkg','yum','dnf','mysql','mysqld','postgres','postgresql','smbd','nmbd'}
KNOWN_PROTOCOLS={'tcp','udp','icmp','icmpv6','sctp','ipv4','ipv6','http','https','tls','dns','ssh','ftp','smtp','imap','pop3',
                 'smb','dcerpc','dhcp','ntp','quic','failed','unknown','http2','mqtt','rdp','snmp','sip','kerberos'}
METHODS={'get','post','put','delete','head','options','patch','connect','trace'}
ACTIONS={'allowed','blocked','alert','pass','drop','reject','accept','denied'}
MISSING='__missing__';OTHER='__other__'

def nested(obj,*path):
    for k in path:
        if not isinstance(obj,dict):return None
        obj=obj.get(k)
    return obj

def cat(x):
    if x is None or not isinstance(x,(str,int,float)):return MISSING
    s=str(x).strip().lower()
    return s if TOKEN.fullmatch(s) else OTHER

def known(x,allowed):
    s=cat(x)
    return s if s in allowed or s==MISSING else OTHER

def program(x):
    if not isinstance(x,str):return MISSING
    return known(x.split('/')[-1],PROGRAMS)

def vendor_id(x):
    s=cat(x)
    if s==MISSING:return s
    return s if s.isdigit() and 1<=len(s)<=12 else OTHER

def number(x):
    try:
        y=float(x)
        return y if math.isfinite(y) else np.nan
    except (TypeError,ValueError,OverflowError):return np.nan

def lognum(x):
    v=number(x)
    return np.log1p(v) if np.isfinite(v) and v>=0 else np.nan

def length(x):
    return len(x) if isinstance(x,(list,tuple,dict,str)) else np.nan

def port(x):
    y=number(x)
    if not np.isfinite(y) or not 0<=y<=65535:return np.nan
    return 0 if y==0 else 1 if y<1024 else 2 if y<49152 else 3

def first(*xs):
    return next((x for x in xs if x is not None),None)

def score_stats(x):
    if isinstance(x,(list,tuple,dict)):
        xs=x.values() if isinstance(x,dict) else x
        v=[number(y) for y in xs];v=[y for y in v if np.isfinite(y)]
        return (max(v),len(v)) if v else (np.nan,0)
    v=number(x);return (v,int(np.isfinite(v)))

def flatten_text(value,limit=16384):
    # Only specified message fields are scanned. No raw text or tokens retained.
    if isinstance(value,str):return value[:limit]
    if isinstance(value,list):
        chunks=[];used=0
        for v in value:
            if not isinstance(v,str):continue
            v=v[:max(0,limit-used)];chunks.append(v);used+=len(v)+1
            if used>=limit:break
        return '\n'.join(chunks)
    return ''

def text_features(j,kind):
    if kind=='aminer':parts=[nested(j,'LogData','RawLogData')]
    else:parts=[j.get('full_log'),nested(j,'data','audit','command'),nested(j,'data','command')]
    msg='\n'.join(flatten_text(x) for x in parts if x is not None)[:16384]
    if not msg:return (0.,0.,0.,0.,*[0]*len(LEXICON))
    hits={m.lastgroup for m in LEX_RE.finditer(msg)}
    return (np.log1p(len(msg)),np.log1p(msg.count('\n')+1),
            sum(c.isdigit() for c in msg)/len(msg),np.log1p(len(msg.split())),
            *[int(k in hits) for k in LEXICON])

def extract(j,kind):
    # Wazuh forwarded Suricata JSON and AMiner records use distinct schema branches.
    r=j.get('rule',{});d=j.get('data',{});a=j.get('AnalysisComponent',{})
    if not isinstance(r,dict):r={}
    if not isinstance(d,dict):d={}
    if not isinstance(a,dict):a={}
    alert=d.get('alert') if isinstance(d.get('alert'),dict) else {}
    flow=d.get('flow') if isinstance(d.get('flow'),dict) else {}
    http=d.get('http') if isinstance(d.get('http'),dict) else {}
    audit=d.get('audit') if isinstance(d.get('audit'),dict) else {}
    freq=j.get('FrequencyData') if isinstance(j.get('FrequencyData'),dict) else {}
    count=j.get('CountData') if isinstance(j.get('CountData'),dict) else {}
    raw_sev=number(alert.get('severity') if kind=='suricata' else r.get('level') if kind=='wazuh' else None)
    cats=(vendor_id(r.get('id')),cat(nested(j,'decoder','name')),cat(nested(j,'decoder','parent')),
          program(nested(j,'predecoder','program_name')),known(first(d.get('proto'),d.get('protocol')),KNOWN_PROTOCOLS),
          known(d.get('app_proto'),KNOWN_PROTOCOLS),known(alert.get('action'),ACTIONS),vendor_id(alert.get('signature_id')),
          known(http.get('http_method'),METHODS),cat(audit.get('type')),program(audit.get('exe')),cat(a.get('AnalysisComponentType')))
    hs=number(http.get('status'));hs=int(hs)//100 if np.isfinite(hs) and 100<=hs<600 else np.nan
    sm,sn=score_stats(a.get('AnomalyScores'))
    nums=(raw_sev,lognum(r.get('frequency')),lognum(length(r.get('groups'))),
          port(first(d.get('src_port'),d.get('srcport'))),port(first(d.get('dest_port'),d.get('dstport'),d.get('dst_port'))),
          lognum(flow.get('pkts_toserver')),lognum(flow.get('pkts_toclient')),lognum(flow.get('bytes_toserver')),lognum(flow.get('bytes_toclient')),
          hs,lognum(http.get('length')),lognum(nested(j,'LogData','LogLinesCount')),
          lognum(length(a.get('AffectedLogAtomPaths'))),lognum(length(a.get('AffectedLogAtomValues'))),lognum(length(a.get('MissingCharacters'))),
          number(a.get('CriticalValue')),number(a.get('ProbabilityThreshold')),
          number(first(freq.get('Confidence'),count.get('Confidence'))),number(first(freq.get('ConfidenceFactor'),count.get('ConfidenceFactor'))),
          lognum(freq.get('LogAtomValuesFrequency')),lognum(freq.get('ExpectedLogAtomValuesFrequency')),lognum(freq.get('WindowSize')),sm,lognum(sn))
    return (*cats,*nums,*text_features(j,kind))

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unique_suffix(z,suffix):
    ns=[n for n in z.namelist() if n.endswith(suffix)]
    if len(ns)!=1:raise ValueError(f'Expected exactly one archive member ending in {suffix}: {ns}')
    return ns[0]
def process_scenario(alerts,raw_zip,author_zip,scenario):
    # One normalized record per original retained provenance; verify exact raw order.
    g=alerts[alerts.scenario==scenario].reset_index(drop=True)
    if g.provenance_id.duplicated().any() or g.alert_id.duplicated().any():raise ValueError('Duplicate provenance or alert IDs')
    want={}
    for i,p in enumerate(g.provenance_id.astype(str)):
        parts=p.split(':',2)
        if len(parts)<2 or parts[0] not in (f'{scenario}_wazuh.json',f'{scenario}_aminer.json'):raise ValueError('Unexpected provenance format')
        k=(parts[0],int(parts[1]))
        if k in want:raise ValueError('Duplicate raw line reference')
        want[k]=i
    cols=g[['alert_id','provenance_id','source','entity','category','event_time','severity_raw','severity']].to_dict('list')
    catout=np.empty((len(g),len(RAW_CAT)),object);numout=np.empty((len(g),len(RAW_NUM)+len(TEXT_NUM)),np.float32)
    matched=np.zeros(len(g),bool);source_counts={s:0 for s in ('wazuh','suricata','aminer')};parsed=skipped=unretained=0
    with author_zip.open(unique_suffix(author_zip,f'{scenario}_alerts.txt')) as cf:
        reader=csv.DictReader(io.TextIOWrapper(cf,encoding='utf-8',newline=''))
        for typ in ('wazuh','aminer'):
            filename=f'{scenario}_{typ}.json'
            with raw_zip.open(unique_suffix(raw_zip,filename)) as f:
                for lineno,line in enumerate(f):
                    if typ=='wazuh' and b'The average number' in line:skipped+=1;continue
                    row=next(reader);parsed+=1
                    ix=want.get((filename,lineno))
                    if ix is None:unretained+=1;continue
                    j=orjson.loads(line)
                    if typ=='wazuh':
                        desc=j['rule']['description'];kind='suricata' if desc.startswith('Suricata: ') else 'wazuh'
                        name=desc if kind=='suricata' else 'Wazuh: '+desc
                        provenance=f'{filename}:{lineno}:id={j.get("id")}'
                    else:
                        kind='aminer';name=j['AnalysisComponent']['AnalysisComponentName'];provenance=f'{filename}:{lineno}'
                    checks=(provenance==str(cols['provenance_id'][ix]),kind==cols['source'][ix],name==row['name'],
                            int(row['time'])==cols['event_time'][ix],row['host']==cols['entity'][ix],row['short']==cols['category'][ix])
                    if not all(checks):raise ValueError(f'Provenance/author metadata mismatch: {scenario} {filename} line {lineno}; checks={checks}')
                    values=extract(j,kind)
                    sev=values[len(RAW_CAT)]
                    if not np.isclose(sev,cols['severity_raw'][ix],equal_nan=True):raise ValueError('Raw severity mismatch')
                    expect=(4-sev)/3 if kind=='suricata' else sev/15 if kind=='wazuh' else np.nan
                    if not np.isclose(expect,cols['severity'][ix],equal_nan=True):raise ValueError('Normalized severity mismatch')
                    catout[ix]=values[:len(RAW_CAT)];numout[ix]=values[len(RAW_CAT):];matched[ix]=True
                    source_counts[kind]+=1
        if next(reader,None) is not None:raise ValueError('Author CSV has unconsumed rows')
    if not matched.all():raise ValueError(f'Unmatched normalized rows: {int((~matched).sum())}')
    result=pd.concat([g[['alert_id']].reset_index(drop=True),pd.DataFrame(catout,columns=RAW_CAT),
                      pd.DataFrame(numout,columns=RAW_NUM+TEXT_NUM)],axis=1)
    audit=dict(scenario=scenario,normalized_rows=len(g),matched_rows=int(matched.sum()),raw_author_rows=parsed,
               skipped_summary_lines=skipped,unretained_raw_rows=unretained,source_counts=source_counts,
               raw_severity_exact_transform_rows=len(g),
               field_nonmissing={k:int((result[k]!=MISSING).sum()) if k in RAW_CAT else int(result[k].notna().sum()) for k in ALL_FEATURES},
               text_feature_nonzero={k:int((result[k]>0).sum()) for k in TEXT_NUM})
    return result,audit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--normalized',required=True);ap.add_argument('--archive',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();root=Path(args.normalized);archive=Path(args.archive);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    conf=dict(version='v11_raw_1',raw_archive_sha256=digest(archive),alerts_sha256=digest(root/'alerts.parquet'),
              extractor_sha256=digest(Path(__file__)),feature_columns=list(ALL_FEATURES))
    p=out/'extract_identity.json'
    if p.exists():
        if json.loads(p.read_text())!=conf:raise ValueError('Raw extraction identity changed: use a new directory')
    else:p.write_text(json.dumps(conf,indent=2))
    alerts=pd.read_parquet(root/'alerts.parquet')
    scenarios=sorted(alerts.scenario.unique());assert set(scenarios)==set(SCENARIOS)
    audits=[]
    with zipfile.ZipFile(archive) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read(unique_suffix(outer,'/ait_ads.zip')))) as rawzip,zipfile.ZipFile(io.BytesIO(outer.read(unique_suffix(outer,'/alerts_csv.zip')))) as authorzip:
            for scenario in scenarios:
                f=out/f'raw_features_{scenario}.parquet';a=out/f'join_{scenario}.json'
                if f.is_file() and a.is_file():
                    audit=json.loads(a.read_text())
                    if audit['features_sha256']!=digest(f):raise ValueError('Damaged raw feature checkpoint')
                    print(scenario,'verified cached features',flush=True)
                else:
                    res,audit=process_scenario(alerts,rawzip,authorzip,scenario)
                    tmp=f.with_suffix('.tmp');res.to_parquet(tmp,index=False,compression='zstd');tmp.replace(f)
                    audit['features_sha256']=digest(f);tmp=a.with_suffix('.tmp');tmp.write_text(json.dumps(audit,indent=2));tmp.replace(a)
                    print(scenario,audit['matched_rows'],'exact joins',flush=True);del res
                audits.append(audit)
    assert sum(a['matched_rows'] for a in audits)==len(alerts)
    summary=[{k:v for k,v in a.items() if not isinstance(v,dict)}|a['source_counts'] for a in audits]
    pd.DataFrame(summary).to_csv(out/'join_audit.csv',index=False)
    pd.DataFrame([dict(scenario=a['scenario'],field=k,nonmissing=v,rows=a['normalized_rows']) for a in audits for k,v in a['field_nonmissing'].items()]).to_csv(out/'feature_coverage.csv',index=False)
    pd.DataFrame([dict(scenario=a['scenario'],field=k,nonzero=v,rows=a['normalized_rows']) for a in audits for k,v in a['text_feature_nonzero'].items()]).to_csv(out/'message_feature_coverage.csv',index=False)
    manifest=dict(**conf,rows=len(alerts),scenarios=scenarios,feature_sha256={a['scenario']:a['features_sha256'] for a in audits})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Raw feature joins verified:',len(alerts),flush=True)
if __name__=='__main__':main()
