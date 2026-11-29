"""Clone (only when missing) the verified official dataset repositories."""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ('EPIC_ANNOTATIONS', 'https://github.com/epic-kitchens/epic-kitchens-100-annotations.git', ROOT/'datasets/epic_kitchens/annotations_source'),
    ('FPVSUM', 'https://github.com/azuxmioy/fpvsum.git', ROOT/'datasets/fpvsum/source'),
    ('EPIC_DOWNLOADER', 'https://github.com/epic-kitchens/epic-kitchens-download-scripts.git', ROOT/'tools/epic_downloader'),
]


def git(*args, timeout=180):
    return subprocess.run(['git', *map(str, args)], capture_output=True, text=True, timeout=timeout)


def acquisition():
    if not shutil.which('git'):
        raise RuntimeError('Git not found. Install Git for Windows, open a fresh CMD and retry.')
    results = []
    for name, url, path in SOURCES:
        print(f'[{name}] {path}', flush=True)
        item = {'name': name, 'url': url, 'path': str(path)}
        if path.exists():
            if not (path/'.git').exists():
                item.update(status='BLOCKED', error='Existing folder is not a Git clone; will not overwrite.')
                results.append(item)
                continue
            rem = git('-C', path, 'remote', 'get-url', 'origin')
            actual = rem.stdout.strip().lower().removesuffix('.git').rstrip('/')
            expected = url.lower().removesuffix('.git').rstrip('/')
            if rem.returncode or actual != expected:
                item.update(status='BLOCKED', error=f'Unexpected Git remote origin: {rem.stdout.strip() or rem.stderr.strip()}')
                results.append(item)
                continue
            item['status'] = 'EXISTS_UNCHANGED'
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            done = git('clone', '--depth', '1', url, path, timeout=180)
            if done.returncode:
                item.update(status='FAILED', error=done.stderr.strip()[-1500:])
                results.append(item)
                continue
            item['status'] = 'CLONED'
        rev = git('-C', path, 'rev-parse', 'HEAD')
        item['commit'] = rev.stdout.strip() if rev.returncode == 0 else None
        print(f"  {item['status']} commit={item['commit']}")
        results.append(item)
    output = ROOT/'_state'/'acquisition_status.json'
    output.parent.mkdir(exist_ok=True,parents=True)
    report = {'release':'0.3.0', 'timestamp_utc':datetime.now(timezone.utc).isoformat(), 'repos':results}
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Acquisition report:', output)
    if any(r['status'] in ('BLOCKED','FAILED') for r in results):
        print('INCOMPLETE: review failed/blocked source clones above',file=sys.stderr)
        return 2
    print('ACQUISITION_COMPLETE: official source repositories available; original videos NOT downloaded')
    return 0

if __name__=='__main__':
    try: sys.exit(acquisition())
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f'ACQUISITION_FAILED: {exc}',file=sys.stderr)
        sys.exit(2)
