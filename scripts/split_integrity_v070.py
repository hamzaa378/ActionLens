"""Audit training/validation split video separation, independent of model predictions."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def read_video_ids(path:Path)->set[str]:
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        csvreader=csv.DictReader(f)
        if not csvreader.fieldnames or 'video_id' not in csvreader.fieldnames:raise ValueError('Missing video_id in '+str(path))
        return {row['video_id'].strip() for row in csvreader if row['video_id'].strip()}

def audit_splits(folder:Path)->dict:
    train=read_video_ids(folder/'EPIC_100_train.csv'); val=read_video_ids(folder/'EPIC_100_validation.csv')
    overlap=sorted(train&val)
    return {'release':'0.7.0','train_video_count':len(train),'validation_video_count':len(val),
            'video_id_overlap':overlap[:30],'overlap_count':len(overlap),
            'status':'DISJOINT' if not overlap else 'LEAKAGE_BLOCKED',
            'caution':'Overlap is at video ID level only; participant/scene independence requires separate inspection. Validation annotations cannot be used for parameter tuning.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=ROOT/'datasets/epic_kitchens/annotations_source');p.add_argument('--out',type=Path,default=ROOT/'reports/v070/split_integrity.json');a=p.parse_args()
    try:
        info=audit_splits(a.folder);a.out.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.out.with_name(a.out.name+'.tmp');tmp.write_text(json.dumps(info,indent=2)+'\n',encoding='utf8');tmp.replace(a.out)
        print('V070_SPLIT_INTEGRITY:',info['status'],'TRAIN:',info['train_video_count'],'VALIDATION:',info['validation_video_count'])
        print('REPORT:',a.out)
        return 0 if info['status']=='DISJOINT' else 2
    except (OSError,ValueError) as ex:print('V070_SPLIT_INTEGRITY: BLOCKED',str(ex),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
