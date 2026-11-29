"""V0.15 train-only top-5 reranker: scan -> freeze protocol -> fit -> dev -> audit.

Train and dev video IDs must belong to disjoint EPIC_100_train participant sets.
The repeatedly inspected EPIC validation P01_11 is always forbidden.
This tool NEVER modifies original TSM model weights or accepted highlights.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions
from actionlens.epic_tsm_v080 import sha256_file, write_json_atomic
from actionlens.trainable_reranker_v150 import (
    PROTOCOL,FEATURES,TrainingProtocolError,validate_protocol,validate_report,
    make_examples,train_reranker,decode,evaluate_development,summarize_by_participant,
    report_fingerprint,correctness_samples,fit_correctness_calibrator,calibration_metrics)


def _read_json(path:Path)->dict:
    data=json.loads(path.read_text(encoding='utf8'))
    if not isinstance(data,dict):raise TrainingProtocolError('JSON object expected')
    return data


def _paths(root:Path,protocol:dict)->dict[str,Path]:
    digest=report_fingerprint(protocol)
    ident=digest[:16]
    return {
        'weights':root/f'weights/actionlens_v150/reranker_{ident}.json',
        'fit':root/f'reports/v150/fit_{ident}.json',
        'development':root/f'reports/v150/development_{ident}.json',
        'decision':root/f'reports/v150/decision_{ident}.json',
    }


def scan(root:Path)->dict:
    folder=root/'outputs/v080_epic_tsm'
    results=[]
    for fp in sorted(folder.glob('*_tsm_windows.json')) if folder.exists() else []:
        try:
            rep=_read_json(fp);vid=fp.name.removesuffix('_tsm_windows.json')
            rows=validate_report(rep,vid)
            if vid.split('_')[0]=='P01':continue
            results.append({'video_id':vid,'participant_id':vid.split('_')[0],
                'prediction_sha256':sha256_file(fp),'windows':len(rows),
                'checkpoint_sha256':rep['model']['checkpoint_sha256']})
        except (ValueError,KeyError,TypeError,OSError):continue
    participants=sorted({r['participant_id'] for r in results})
    found={'release':'0.15.0','status':'INVENTORY_ONLY_NO_DATASET_DOWNLOAD',
      'valid_training_eligible_reports':results,'eligible_participants':participants,
      'required_train_participants':3,'required_development_participants':2,
      'inspected_validation_P01_11_excluded':True,
      'note':'Report inventory is NOT a train/dev split. Manually lock a participant-disjoint manifest using EPIC_100_train only.',
      'sample_protocol':{'protocol':PROTOCOL,'annotations':'EPIC_100_train.csv',
          'frozen_before_annotations':True,'automatic_promotion':False,
          'checkpoint_sha256':'REPLACE_WITH_THE_VERIFIED_CHECKPOINT_SHA256',
          'train':[],'development':[]}}
    out=root/'reports/v150/training_readiness.json'
    write_json_atomic(out,found)
    return found


def _load_manifest(root:Path,path:Path)->tuple[dict,dict,str,Path]:
    path=path.resolve();manifest=_read_json(path)
    splits=validate_protocol(manifest)
    digest=report_fingerprint(manifest)
    ckpt=root/'weights/epic100/tsm_rgb.ckpt'
    if not ckpt.is_file() or sha256_file(ckpt)!=manifest['checkpoint_sha256']:
        raise TrainingProtocolError('Pinned original official TSM checkpoint absent/changed')
    return manifest,splits,digest,root/'datasets/epic_kitchens/annotations_source/EPIC_100_train.csv'


def _video(root:Path,item:dict,digest:str)->dict:
    fp=root/f'outputs/v080_epic_tsm/{item["video_id"]}_tsm_windows.json'
    if not fp.is_file() or sha256_file(fp)!=item['prediction_sha256']:
        raise TrainingProtocolError('Missing or altered frozen predictions: '+item['video_id'])
    rep=_read_json(fp)
    validate_report(rep,item['video_id'],digest)
    return rep


def _training_data(root:Path,items:list,ckpt_digest:str,annotations:Path)->tuple[list,list,dict]:
    examples=[];calibration=[];video_summary=[]
    for item in items:
        rep=_video(root,item,ckpt_digest)
        gt=read_actions(annotations,item['video_id'])
        if not gt:raise TrainingProtocolError('No official training annotations for '+item['video_id'])
        ex,stats=make_examples(rep,gt,item['video_id'])
        examples.extend(ex)
        calibration.extend(correctness_samples(rep,gt,item['video_id']))
        video_summary.append({'video_id':item['video_id'],'participant_id':item['participant_id'],**stats})
    return examples,calibration,{'video_count':len(items),'participants':len({r['participant_id'] for r in items}),
                     'per_video':video_summary,'eligible':sum(x['eligible'] for x in video_summary),
                     'recoverable':sum(x['top5_recoverable'] for x in video_summary),
                     'outside_top5':sum(x['outside_top5'] for x in video_summary)}


def _fit_artifact(root:Path,manifest:dict,items:list,digest:str,annotation:Path)->tuple[dict,dict]:
    examples,cal_samples,stats=_training_data(root,items,manifest['checkpoint_sha256'],annotation)
    weights,history=train_reranker(examples)
    calweights,calinfo=fit_correctness_calibrator(cal_samples)
    artifact={'release':'0.15.0','status':'TRAIN_ONLY_POSTPROCESSOR_NOT_TSM_FINETUNING',
       'protocol_sha256':digest,'official_tsm_checkpoint_sha256':manifest['checkpoint_sha256'],
       'training_annotations_sha256':sha256_file(annotation),
       'fit_participant_ids':sorted({r['participant_id'] for r in items}),
       'fit_video_ids':[r['video_id'] for r in items],
       'features':list(FEATURES),'feature_weights':weights,'training_hyperparameters':history,
       'correctness_calibrator_features':['top1_score','top1_minus_top2','top5_mass','prev_top1_match','next_top1_match'],
       'correctness_calibrator_weights':calweights,'correctness_calibrator_fit':calinfo,
       'source_predictions_frozen':True,'P01_11_validation_used':False,
       'automatic_promotion':False,'production_inference_modified':False}
    summary={'release':'0.15.0','status':'TRAIN_FIT_ONLY_NO_DEV_EVIDENCE',
       'protocol_sha256':digest,'training_data':stats,'optimizer':history,'correctness_calibrator':calinfo,
       'artifact_fingerprint':report_fingerprint(artifact),'annotation_split':'EPIC_100_train.csv',
       'limitations':['Training only: no independent accuracy claim',
                      'Top-5 restricted predictions cannot recover excluded GT pairs',
                      'TSM backbone weights are not modified']}
    return artifact,summary


def run_train(root:Path,path:Path)->dict:
    manifest,split,digest,ann=_load_manifest(root,path)
    p=_paths(root,manifest)
    for q in split['development']:
        _video(root,q,manifest['checkpoint_sha256'])  # lock dev predictions without viewing dev annotations
    if any(q.exists() for q in p.values()):
        raise TrainingProtocolError('This frozen protocol already has outputs; no overwrite or implicit retraining')
    artifact,fit=_fit_artifact(root,manifest,split['train'],digest,ann)
    write_json_atomic(p['weights'],artifact)
    write_json_atomic(p['fit'],fit)
    return {'status':'TRAIN_ONLY_RERANKER_FITTED_NO_PROMOTION',
            'trained_participants':len(artifact['fit_participant_ids']),
            'weights_file':str(p['weights']),'fit_report':str(p['fit'])}


def _verify_train(root:Path,manifest:dict,split:dict,digest:str,ann:Path,p:dict)->dict:
    if not p['weights'].is_file() or not p['fit'].is_file():
        raise TrainingProtocolError('Training artifact/report missing')
    saved=_read_json(p['weights']);summary=_read_json(p['fit'])
    # Training-only replay: no development annotations accessed here.
    expected,report=_fit_artifact(root,manifest,split['train'],digest,ann)
    if saved!=expected or summary!=report:
        raise TrainingProtocolError('Frozen training model or provenance differs from deterministic replay')
    return saved


def _development(root:Path,manifest:dict,split:dict,digest:str,ann:Path,p:dict)->dict:
    artifact=_verify_train(root,manifest,split,digest,ann,p)
    rows=[]
    for item in split['development']:
        rep=_video(root,item,manifest['checkpoint_sha256'])
        gt=read_actions(ann,item['video_id'])
        if not gt:raise TrainingProtocolError('No official training-split development labels for '+item['video_id'])
        decision=decode(rep,artifact['feature_weights'])
        r=evaluate_development(rep,gt,decision)
        r['calibration']=calibration_metrics(correctness_samples(rep,gt,item['video_id']),
                                             artifact['correctness_calibrator_weights'])
        rows.append({'video_id':item['video_id'],'participant_id':item['participant_id'],
                    'prediction_sha256':item['prediction_sha256'],**r})
    return {'release':'0.15.0','status':'DEVELOPMENT_ONLY_NOT_HELDOUT_OR_OFFICIAL_SCORE',
       'protocol_sha256':digest,'model_fingerprint':report_fingerprint(artifact),
       'developer_selected_best_method':False,'automatic_promotion':False,
       'original_tsm_outputs_modified':False,
       'per_video':rows,'grouped_results':summarize_by_participant(rows),
       'interpretation':'Do not choose or tune the reranker using these development results and then claim an independent test.'}


def run_development(root:Path,path:Path)->dict:
    manifest,split,digest,ann=_load_manifest(root,path)
    p=_paths(root,manifest)
    if p['development'].exists():raise TrainingProtocolError('Development score already frozen; no overwrite')
    outcome=_development(root,manifest,split,digest,ann,p)
    write_json_atomic(p['development'],outcome)
    return {'status':outcome['status'],'participant_groups':outcome['grouped_results']['participant_groups'],
            'paired_delta_pair_agreement':outcome['grouped_results']['mean_delta_pair_agreement'],
            'paired_delta_temporal_map':outcome['grouped_results']['mean_delta_internal_map'],
            'report':str(p['development'])}


def run_audit(root:Path,path:Path)->dict:
    manifest,split,digest,ann=_load_manifest(root,path)
    p=_paths(root,manifest)
    _verify_train(root,manifest,split,digest,ann,p)
    if p['development'].exists():
        if _read_json(p['development'])!=_development(root,manifest,split,digest,ann,p):
            raise TrainingProtocolError('Development report is not reproducible')
    return {'status':'V150_TRAIN_DEV_PROVENANCE_REPRODUCIBLE',
            'development_present':p['development'].is_file(),
            'model':str(p['weights']),'report':str(p['development'])}


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',required=True,choices=['scan','train','development','audit'])
    ap.add_argument('--manifest',type=Path,help='Researcher-locked official TRAIN-split participant manifest')
    args=ap.parse_args()
    if args.mode!='scan' and args.manifest is None:
        ap.error('--manifest is required except for scan')
    try:
        if args.mode=='scan':result=scan(ROOT)
        elif args.mode=='train':result=run_train(ROOT,args.manifest)
        elif args.mode=='development':result=run_development(ROOT,args.manifest)
        else:result=run_audit(ROOT,args.manifest)
    except (ValueError,TypeError,KeyError,OSError,RuntimeError,OverflowError) as exc:
        print('V150_RERANKER: BLOCKED:',str(exc),file=sys.stderr);return 2
    print('V150_RERANKER:',result['status'])
    for k,v in result.items():
        if k!='status':print(k.upper()+':',v if k!='valid_training_eligible_reports' else len(v))
    return 0
if __name__=='__main__':raise SystemExit(main())
