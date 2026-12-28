"""Private local content-addressed cache. Pickles are generated/read only inside
this runtime's private cache directory, never imported from Drive or downloads."""
import hashlib,json,os,pickle,shutil,time,uuid
from pathlib import Path

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def key(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic_copy(src,dst):
    src=Path(src);dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_name(dst.name+'.tmp-'+uuid.uuid4().hex)
    try:
        shutil.copyfile(src,tmp)
        if digest(src)!=digest(tmp):raise IOError('Copy checksum mismatch: '+str(dst))
        os.replace(tmp,dst)
    finally:tmp.unlink(missing_ok=True)
def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    try:
        tmp.write_text(json.dumps(obj,allow_nan=False));os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)
def get(root,identity):
    root=Path(root);h=key(identity);p=root/(h+'.pkl');m=root/(h+'.json')
    if not p.is_file() or not m.is_file():return None
    try:
        meta=json.loads(m.read_text())
        if meta['identity']!=identity or meta['sha256']!=digest(p):raise ValueError('cache verification failed')
        with p.open('rb') as f:obj=pickle.load(f)
        os.utime(p,None);return obj
    except Exception as e:
        print('Ignoring damaged local cache',p.name,type(e).__name__,flush=True)
        p.unlink(missing_ok=True);m.unlink(missing_ok=True);return None
def put(root,identity,data,max_gb):
    root=Path(root);root.mkdir(parents=True,exist_ok=True,mode=0o700)
    h=key(identity);p=root/(h+'.pkl');m=root/(h+'.json');tmp=p.with_name(p.name+'.tmp-'+uuid.uuid4().hex)
    if max_gb<=0:return False
    if shutil.disk_usage(root).free<3*1024**3:
        print('Cache write skipped: less than 3 GiB free',flush=True);return False
    # Estimate disk pressure before writing; cap local cache and retain at least 3 GiB free.
    try:
        with tmp.open('wb') as f:pickle.dump(data,f,protocol=5)
        size=tmp.stat().st_size;cap=int(max_gb*1024**3)
        if size>cap or shutil.disk_usage(root).free<3*1024**3:
            print('Cache item too large or free-space guard triggered; skipping',flush=True);return False
        prior=sorted((x for x in root.glob('*.pkl') if x!=p),key=lambda x:x.stat().st_mtime)
        total=sum(x.stat().st_size for x in prior)
        for x in prior:
            if total+size<=cap:break
            total-=x.stat().st_size;x.unlink();x.with_suffix('.json').unlink(missing_ok=True)
        os.replace(tmp,p);atomic_json(m,{'identity':identity,'sha256':digest(p)})
        return True
    except OSError as e:
        print('Optional cache write failed:',type(e).__name__,str(e),flush=True);return False
    finally:tmp.unlink(missing_ok=True)
