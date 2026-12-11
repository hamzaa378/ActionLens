"""Stage an audited ActionLens snapshot into a clean, separate Git clone. Never commits or pushes."""
import argparse, hashlib, json, os, shutil, subprocess
from pathlib import Path
from verify_publication import ROOT, verify, require

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clone',required=True,type=Path);a=p.parse_args();dest=a.clone.resolve()
    require(dest!=ROOT and ROOT not in dest.parents and dest not in ROOT.parents,'Use a separate clone')
    verify()
    def git(*args):return subprocess.check_output(['git','-C',str(dest),*args])
    require(git('rev-parse','--show-toplevel').decode().strip().replace('\\','/').casefold()==dest.as_posix().casefold(),'Clone root required')
    require(not git('status','--porcelain','--untracked-files=all').strip(),'Clone must have a clean worktree')
    branch=git('branch','--show-current').decode().strip();require(branch.startswith('research/v0.50.0-'),'Create a separate research/v0.50.0-* branch first')
    m=json.loads((ROOT/'PUBLICATION_MANIFEST.json').read_text());ret=json.loads((ROOT/'research/reproduction/retired_legacy_files.json').read_text())['retired']
    paths=[r['path'] for r in m['files']]+['PUBLICATION_MANIFEST.json']; allowed=set(paths)|{r['path'] for r in ret}
    tracked=set(git('ls-files','-z').decode().strip('\0').split('\0'))
    def checked(n):
        q=dest/n;require(q.resolve().is_relative_to(dest),'Unsafe path: '+n)
        for part in [q,*q.parents]:
            if part==dest:break
            require(not part.is_symlink() and not getattr(part,'is_junction',lambda:False)(),'Linked path: '+str(part))
        return q
    for n in paths:checked(n)
    retired=[]
    for r in ret:
        q=checked(r['path'])
        if q.exists():
            require(q.is_file() and r['path'] in tracked,'Untracked retirement target: '+r['path'])
            require(hashlib.sha256(q.read_bytes()).hexdigest()==r['sha256'],'Remote legacy file differs; review manually: '+r['path'])
            retired.append(r['path'])
    # Copy only manifest paths; preserve unrelated remote files. Retire only exact known bytes.
    for n in paths:
        q=checked(n);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    for n in retired:checked(n).unlink()
    # Bounded argument batches for Windows command-length limits.
    tostage=paths+retired
    for i in range(0,len(tostage),30):git('add','-A','--',*tostage[i:i+30])
    staged=set(git('diff','--cached','--name-only','-z').decode().strip('\0').split('\0'))-{' ' ,''};require(staged<=allowed,'Unexpected staged paths')
    fmt=git('rev-parse','--show-object-format').decode().strip();require(fmt in ('sha1','sha256'),'Unsupported Git object format')
    index={}
    for line in git('ls-files','-s','-z').decode().split('\0'):
        if not line:continue
        meta,n=line.split('\t',1);mode,h,stage=meta.split();require(stage=='0','Unmerged index');index[n]=h
    for n in paths:
        b=(ROOT/n).read_bytes();h=hashlib.new(fmt,b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest();require(index.get(n)==h,'Staged byte mismatch: '+n)
    require(all(r['path'] not in index for r in ret),'Retired path still indexed')
    print(f'STAGING PASS: {len(paths)} snapshot files verified, {len(retired)} exact legacy files removed, {len(staged)} changed paths staged.')
    extras=sorted(tracked-allowed)
    if extras:print(f'{len(extras)} existing non-snapshot tracked paths left unchanged; review their presence before committing.')
    print('No commit or push performed. Review git diff --cached --stat and git status before committing.')
if __name__=='__main__':main()
