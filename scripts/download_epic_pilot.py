"""Inspect or explicitly download only a small EPIC pilot using official tooling.

A DRY RUN never downloads media. The execute mode requires the separate CMD
confirmation and the official split/checksum CSVs; we do not fabricate them.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]


def plan_download(root: Path, max_videos: int = 1):
    manifest=root/'datasets/manifests/epic_validation_pilot.csv'
    if not manifest.is_file():
        raise FileNotFoundError('Missing pilot manifest. Run RUN_08_AUTO_DATASET_SETUP first.')
    with manifest.open(encoding='utf-8', newline='') as fh:
        rows=list(csv.DictReader(fh))
    ids=list(dict.fromkeys(row['video_id'] for row in rows if row.get('video_id')))
    if not ids or len(ids)>50 or any(not re.fullmatch(r'P\d{2}_\d{2,3}',i) for i in ids):
        raise ValueError('Invalid pilot video IDs/size. Rebuild pilot manifest.')
    if not 1 <= max_videos <= 50:
        raise ValueError('max_videos must be 1 to 50')
    ids = ids[:max_videos]
    downloader=root/'tools/epic_downloader'
    verified=downloader/'epic_video_downloader_verify.py'
    legacy=downloader/'epic_downloader.py'
    out=root/'datasets/epic_kitchens/videos_download'
    data=downloader/'data'
    required=['epic_55_splits.csv','epic_100_splits.csv','md5.csv']
    missing=[x for x in required if not (data/x).is_file()]
    # The verified downloader can skip previously verified files and keep .part downloads.
    if verified.is_file():
        selected=verified
        cmd=[sys.executable,str(selected),'--specific-videos',','.join(ids),
             '--output-path',str(out),'--max-retries','3',
             '--report',str(root/'reports/epic_media_download_report.csv')]
    else:
        selected=legacy
        cmd=[sys.executable,str(selected),'--videos','--specific-videos',','.join(ids),
             '--output-path',str(out)]
    return {'ids':ids,'out':out,'command':cmd,'downloader':selected,'missing_metadata':missing,
            'metadata_dir':data}


def main():
    p=argparse.ArgumentParser(description='Small EPIC video pilot; dry run by default')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--max-videos',type=int,default=1,help='Default is just ONE potentially large video')
    a=p.parse_args()
    root=a.root.resolve()
    try:
        plan=plan_download(root)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print('EPIC_VIDEO_PILOT_BLOCKED:',exc,file=sys.stderr)
        return 2
    print('EPIC pilot IDs:',','.join(plan['ids']))
    print('Destination:',plan['out']/'EPIC-KITCHENS')
    print('Selected official downloader:',plan['downloader'])
    print('Command:', subprocess.list2cmdline(plan['command']))
    if not plan['downloader'].is_file():
        print('OFFICIAL_DOWNLOADER: MISSING (metadata source acquisition required)')
    if plan['missing_metadata']:
        print('OFFICIAL_SPLIT_CHECKSUM_METADATA: MISSING',','.join(plan['missing_metadata']))
        print('Metadata expected under:',plan['metadata_dir'])
        print('See official downloader README and docs/DATASET_ACQUISITION.md.')
        print('These are NOT replaced by EPIC_100_validation.csv.')
    else:
        print('OFFICIAL_SPLIT_CHECKSUM_METADATA: PRESENT (content not yet validated)')
    if not a.execute:
        print('EPIC_VIDEO_DRY_RUN: COMPLETE. No original videos requested.')
        return 0
    if not plan['downloader'].is_file() or plan['missing_metadata']:
        print('EPIC_VIDEO_DOWNLOAD: BLOCKED; missing official resources. No downloads started.',file=sys.stderr)
        return 3
    plan['out'].mkdir(parents=True,exist_ok=True)
    (root/'reports').mkdir(exist_ok=True,parents=True)
    print('EPIC_VIDEO_DOWNLOAD: STARTED (official script, opt-in)',flush=True)
    return subprocess.call(plan['command'],cwd=str(plan['downloader'].parent))


if __name__=='__main__': sys.exit(main())
