"""V0.16 cohort planning, optional media acquisition, bounded GPU inference and freeze.

No annotation labels are loaded for cohort selection, downloads or inference.
Train-only annotations are consumed only later by the v0.15 training tool.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.training_cohort_v160 import (
    CohortError, training_catalog, draft_cohort, lock_cohort, load_lock,
    cohort_rows, local_media, audit_cohort, freeze_v150_protocol,
    read_json, write_report, OUT_REL)


def plan_download(root: Path, maximum:int=1) -> dict:
    if maximum!=1:
        raise CohortError('One large training video per download operation; maximum must be 1')
    cohort=load_lock(root)
    wanted=[r['video_id'] for r in cohort_rows(cohort) if local_media(root,r['video_id']) is None]
    if not wanted:
        return {'status':'ALL_COHORT_MEDIA_PRESENT','selected_video_ids':[], 'command':None,
                'large_media_download_started':False}
    vid=wanted[0]
    repo=root/'tools/epic_downloader'
    verified=repo/'epic_video_downloader_verify.py'
    legacy=repo/'epic_downloader.py'
    downloader=verified if verified.is_file() else legacy
    output=root/'datasets/epic_kitchens/videos_download'
    if downloader==verified:
        command=[sys.executable,str(downloader),'--specific-videos',vid,
                 '--output-path',str(output),'--max-retries','3',
                 '--report',str(root/'reports/v160/training_media_download_report.csv')]
    else:
        command=[sys.executable,str(downloader),'--videos','--specific-videos',vid,
                 '--output-path',str(output)]
    required=['epic_55_splits.csv','epic_100_splits.csv','md5.csv']
    missing=[v for v in required if not (repo/'data'/v).is_file()]
    return {'status':'READY_FOR_OPTIONAL_SINGLE_VIDEO_DOWNLOAD' if downloader.is_file() and not missing else 'BLOCKED_OFFICIAL_DOWNLOADER_NOT_READY',
            'selected_video_ids':[vid], 'remaining_missing_media':len(wanted),
            'official_downloader':str(downloader),'missing_downloader_metadata':missing,
            'command':command,'large_media_download_started':False,
            'note':'Requires DOWNLOAD authorization. Original EPIC media can be gigabytes.'}


def run_download(root:Path) -> dict:
    result=plan_download(root)
    if result['status']!='READY_FOR_OPTIONAL_SINGLE_VIDEO_DOWNLOAD':
        raise CohortError('Official downloader not ready; inspect RUN_92 dry-run report')
    downloader=root/'tools/epic_downloader'
    git=shutil.which('git')
    if not git:raise CohortError('Git unavailable for verification of official downloader origin')
    remote=subprocess.run([git,'-C',str(downloader),'remote','get-url','origin'],
                          text=True,capture_output=True,timeout=15)
    origin=remote.stdout.strip().lower().removesuffix('.git').rstrip('/')
    if remote.returncode or origin!='https://github.com/epic-kitchens/epic-kitchens-download-scripts':
        raise CohortError('Refusing to execute downloader with unverified Git origin')
    p=subprocess.run(result['command'],cwd=str(downloader),check=False)
    if p.returncode:raise CohortError('Official downloader failed; inspect its output, resume explicitly')
    result['status']='DOWNLOAD_COMMAND_COMPLETED_CHECK_MEDIA_INVENTORY'
    result['large_media_download_started']=True
    return result


def infer_one(root:Path, device:str='auto')->dict:
    cohort=load_lock(root)
    inventory=audit_cohort(root)
    if inventory['rejected_predictions']:
        raise CohortError('Existing model predictions invalid; refuse overwrite')
    present={r['video_id'] for r in inventory['complete_predictions']}
    available=[r['video_id'] for r in cohort_rows(cohort)
               if r['video_id'] not in present and local_media(root,r['video_id']) is not None]
    if not available:
        return {'status':'NO_PENDING_LOCAL_VIDEO','complete':len(present),'missing_media':inventory['missing_media']}
    vid=available[0]
    video=local_media(root,vid)
    destination=root/OUT_REL
    if (destination/(vid+'_tsm_windows.json')).exists():
        raise CohortError('Existing prediction file is invalid or incomplete; do not overwrite')
    # Reuse EXACT official model adapter, strict weights_only=True, resumable journal.
    from run_epic_tsm_v080 import inference
    result=inference(root/'weights/epic100/tsm_rgb.ckpt',
                     root/'tools/epic100_official_action_models',video,
                     max_windows=0,device=device,window=4.,stride=2.,output_dir=destination)
    new_audit=audit_cohort(root)
    if vid not in {r['video_id'] for r in new_audit['complete_predictions']}:
        raise CohortError('Inference completed but integrity validation did not pass for '+vid)
    return {'status':'ONE_TRAIN_SPLIT_VIDEO_INFERRED','video_id':vid,
            'complete':len(new_audit['complete_predictions']), 'model_report':result['windows_path'],
            'new_inference_reused_existing_pretrained_tsm':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('catalog','plan','lock','download-plan','download','infer-one','freeze','audit'),required=True)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--authorize',choices=('LOCK','DOWNLOAD','INFER'),default=None)
    parser.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    args=parser.parse_args()
    root=args.root.resolve()
    try:
        if args.mode=='catalog':
            meta=training_catalog(root)
            result={'status':'OFFICIAL_TRAIN_METADATA_AVAILABLE',
                    'video_count':len(meta['videos']),'participant_count':len(meta['participants']),
                    'P01_excluded':True,'training_metadata_sha256':meta['training_metadata_sha256']}
        elif args.mode=='plan':result=draft_cohort(root)
        elif args.mode=='lock':
            if args.authorize!='LOCK':raise CohortError('Explicit LOCK authorization required')
            result=lock_cohort(root)
        elif args.mode=='download-plan':result=plan_download(root)
        elif args.mode=='download':
            if args.authorize!='DOWNLOAD':raise CohortError('Explicit DOWNLOAD authorization required')
            result=run_download(root)
        elif args.mode=='infer-one':
            if args.authorize!='INFER':raise CohortError('Explicit INFER authorization required')
            result=infer_one(root,args.device)
        elif args.mode=='freeze':
            result=freeze_v150_protocol(root)
            result={'status':'V150_TRAIN_PROTOCOL_LOCKED_READY_TO_FIT',
                    'training_video_ids':[r['video_id'] for r in result['train']],
                    'development_video_ids':[r['video_id'] for r in result['development']]}
        else:result=audit_cohort(root)
        print('V160_TRAINING_DATA:',result.get('status','UNKNOWN'))
        print(json.dumps(result,indent=2,ensure_ascii=False))
        if args.mode in ('audit','catalog'):
            write_report(root/'reports/v160/training_data_status.json',result)
        return 0
    except (CohortError,ValueError,KeyError,FileNotFoundError,RuntimeError,OSError,subprocess.TimeoutExpired) as exc:
        print('V160_TRAINING_DATA_BLOCKED:',str(exc),file=sys.stderr)
        return 2

if __name__=='__main__':raise SystemExit(main())
