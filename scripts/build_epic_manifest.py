"""Deterministic pilot metadata, separate from any official challenge manifest."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.foundation import read_epic_annotations, select_epic_pilot, find_epic_video


def build(root:Path,limit:int=5):
    src=root/'datasets'/'epic_kitchens'/'annotations_source'/'EPIC_100_validation.csv'
    records=read_epic_annotations(src)
    chosen=select_epic_pilot(records,limit)
    if not chosen:
        raise ValueError(f'No usable EPIC annotation records in {src}')
    outdir=root/'datasets'/'manifests'
    outdir.mkdir(parents=True,exist_ok=True)
    csv_path=outdir/'epic_validation_pilot.csv'
    columns=['video_id','split','action_count','last_annotated_action_end_s','video_status','video_path']
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        for item in chosen:
            video=find_epic_video(root,item['video_id'])
            w.writerow({'video_id':item['video_id'],'split':'official_validation',
                'action_count':item['action_count'],'last_annotated_action_end_s':round(item['annotated_end_s'],3),
                'video_status':'PRESENT_UNCHECKED' if video else 'NOT_DOWNLOADED',
                'video_path':str(video.relative_to(root)) if video else ''})
    meta={'source':str(src),'pilot_is_official_samsung_manifest':False,'total_distinct_validation_video_ids':len(records),
      'pilot_video_ids':[x['video_id'] for x in chosen],
      'warning':'Action end timestamps are NOT full video durations; video presence is not integrity verification.'}
    (outdir/'epic_pilot_info.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(f'EPIC_PILOT_CREATED: {len(chosen)} of {len(records)} annotated validation videos')
    print('Manifest:',csv_path)
    print('Video IDs:',','.join(meta['pilot_video_ids']))
    print('Media not present yet is normal. Use the explicit optional downloader after dry run.')
    return csv_path

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=5)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    try:build(args.root.resolve(),args.count)
    except (ValueError,FileNotFoundError,OSError) as exc:
        print(f'BUILD_MANIFEST_FAILED: {exc}',file=sys.stderr)
        sys.exit(2)
