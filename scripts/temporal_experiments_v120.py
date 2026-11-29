"""v0.12 model-only temporal fusion and optional exploratory post-hoc evaluation.

No checkpoint/model weights are changed, no new model downloads are required,
and official annotations are loaded ONLY in --mode posthoc. No automatic winner.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.action_eval import detection_metrics,validate_predictions
from actionlens.epic_actions import read_actions
from actionlens.epic_tsm_v080 import sha256_file,write_json_atomic
from actionlens.epic_selection_v090 import validate_full_windows
from actionlens.performance_v110 import _event_correctness
from actionlens.temporal_refinement_v120 import all_presets,PRESET_IDS


def verified_model(root:Path,video_id:str)->tuple[dict,str]:
    if not video_id or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_' for c in video_id):
        raise ValueError('Invalid video identifier')
    path=root/f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json'
    checkpoint=root/'weights/epic100/tsm_rgb.ckpt'
    report=json.loads(path.read_text(encoding='utf8'))
    rows,_,full=validate_full_windows(report)
    if not full or not rows or rows[0]['video_id']!=video_id:
        raise ValueError('A complete matching video model report is required')
    if not checkpoint.is_file() or sha256_file(checkpoint)!=report['model']['checkpoint_sha256']:
        raise ValueError('Checkpoint digest mismatch; do not mix model provenance')
    return report,hashlib.sha256(path.read_bytes()).hexdigest()


def build_report(model:dict,source_sha:str)->dict:
    candidates=all_presets(model)
    if not isinstance(model.get('event_predictions'),list):
        raise ValueError('Model inference lacks baseline events')
    video_id=model['raw_windows'][0]['video_id'];duration=float(model['model']['video_duration'])
    baseline=validate_predictions(model['event_predictions'],video_id=video_id,duration=duration)
    return {'release':'0.12.0','status':'FROZEN_TEMPORAL_CANDIDATES_MODEL_ONLY_NO_GROUND_TRUTH',
      'video_id':video_id,'source_model_report_sha256':source_sha,
      'checkpoint_sha256':model['model']['checkpoint_sha256'],
      'baseline_event_count':len(baseline),'model_windows':len(model['raw_windows']),
      'baseline_method':'V080_STRIDE_DERIVED_EVENTS',
      'candidates':candidates,'presets_locked_before_exploratory_scoring':True,
      'automatic_model_or_preset_selection':False,
      'weights_changed':False,'source_model_unchanged':True,
      'caution':'P01_11 has been examined repeatedly. Do not select a preset from these exploratory scores.'}


def _precision_recall(gt, predictions, threshold):
    rows=_event_correctness(gt,predictions,threshold)
    tp=sum(bool(x['correct']) for x in rows);fp=len(rows)-tp;fn=len(gt)-tp
    return {'tp':tp,'fp':fp,'fn':fn,
            'precision':round(tp/(tp+fp),6) if tp+fp else 0.,
            'recall':round(tp/(tp+fn),6) if tp+fn else 0.,
            'f1':round(2*tp/(2*tp+fp+fn),6) if 2*tp+fp+fn else 0.}


def comparison(model:dict,experiments:dict,gt:list)->dict:
    video_id=experiments['video_id'];duration=float(model['model']['video_duration'])
    if not gt or any(a.video_id!=video_id for a in gt):
        raise ValueError('Missing or mixed official action annotations')
    grouped={'V080_STRIDE_DERIVED_EVENTS':validate_predictions(model['event_predictions'],video_id=video_id,duration=duration)}
    for name,c in experiments['candidates'].items():
        if name not in PRESET_IDS or c['preset']!=name:
            raise ValueError('Unrecognized or mutated experiment preset')
        grouped[name]=validate_predictions(c['candidate_events'],video_id=video_id,duration=duration)
    metrics={}
    for name,preds in grouped.items():
        ap=detection_metrics(gt,preds)
        metrics[name]={'count':len(preds),'internal_map':ap['mean_map'],
                       'map_by_iou':ap['threshold_metrics'],
                       'prf_by_iou':{str(t):_precision_recall(gt,preds,t) for t in (.1,.2,.3,.4,.5)}}
    return {'release':'0.12.0','status':'EXPLORATORY_ONE_VIDEO_POSTHOC_NOT_HOLDOUT',
      'video_id':video_id,'source_model_report_sha256':experiments['source_model_report_sha256'],
      'gt_instances':len(gt),'fixed_variants':metrics,
      'selected_method':None,'automatic_winner_selection':False,
      'independent_videos':0,'valid_confidence_intervals':None,
      'limitations':['Single repeatedly inspected EPIC validation video',
                     'Not an official action-detection mAP evaluation',
                     'No parameter/preset chosen with this ground truth',
                     'F1 and mAP can differ because confidence ranking affects AP',
                     'Candidate temporal boundaries are still grid estimates']}


def _save(path:Path,data:dict)->None:
    write_json_atomic(path,data)


def _escape(x):return html.escape(str(x),quote=True)


def dashboard(experiments:dict,supervised:dict|None=None)->str:
    trials=experiments['candidates']
    rows=[('V080_STRIDE_DERIVED_EVENTS',experiments['baseline_event_count'],None)]
    rows.extend((key,val['event_count'],val['abstained_fraction']) for key,val in sorted(trials.items()))
    body=''.join('<tr><td>'+_escape(n)+'</td><td>'+_escape(c)+'</td><td>'+(_escape(p) if p is not None else 'N/A')+'</td></tr>' for n,c,p in rows)
    table='<table><thead><tr><th>Frozen method</th><th>Event intervals</th><th>Abstained time fraction</th></tr></thead><tbody>'+body+'</tbody></table>'
    if supervised:
        metricrows=''.join('<tr><td>'+_escape(n)+'</td><td>'+_escape(v['internal_map'])+'</td><td>'+_escape(v['prf_by_iou']['0.1']['f1'])+'</td><td>'+_escape(v['prf_by_iou']['0.3']['f1'])+'</td><td>'+_escape(v['prf_by_iou']['0.5']['f1'])+'</td></tr>' for n,v in sorted(supervised['fixed_variants'].items()))
        table+='<h2>Exploratory post-hoc annotated comparison — NOT held out</h2><table><thead><tr><th>Method</th><th>Internal mAP</th><th>F1 @ 0.1</th><th>F1 @ 0.3</th><th>F1 @ 0.5</th></tr></thead><tbody>'+metricrows+'</tbody></table>'
        table+='<p><strong>Do not choose the best method from this table.</strong> P01_11 has already been reviewed repeatedly. Run a separately frozen protocol on unseen participant-disjoint videos.</p>'
    else:
        table+='<p>No annotations loaded: no accuracy, recall, F1 or temporal AP values are available.</p>'
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
      '<title>ActionLens v0.12 temporal experiments</title><style>body{max-width:1000px;margin:32px auto;padding:18px;background:#f6f8fb;color:#1b3043;font:15px/1.6 system-ui}main{background:white;border:1px solid #ccd5df;border-radius:14px;padding:26px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:12px;border-bottom:1px solid #d6dee7}th{background:#eef3fb}p{max-width:850px}</style></head><body><main>'
      '<h1>ActionLens · Temporal improvement experiments</h1><p>Video '+_escape(experiments['video_id'])+'. Frozen, model-only candidates. No retraining and no official benchmark claim.</p>'
      '<h2>Model-only candidate diagnostics</h2>'+table+'<p>Original v0.9.1 highlights, TSM checkpoint, and inference JSON remain untouched.</p>'
      '</main></body></html>')


def run(root:Path,video_id:str,mode:str)->dict:
    model,source_sha=verified_model(root,video_id)
    experiments=build_report(model,source_sha)
    out=root/'reports/v120';out.mkdir(parents=True,exist_ok=True)
    resultfile=out/f'{video_id}_frozen_temporal_experiments.json'
    gtfile=out/f'{video_id}_exploratory_temporal_comparison.json'
    dashboardfile=out/f'{video_id}_temporal_experiment_dashboard.html'
    supervised=None
    if mode=='posthoc':
        gt=read_actions(root/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv',video_id)
        supervised=comparison(model,experiments,gt)
    if mode=='audit':
        actual=json.loads(resultfile.read_text(encoding='utf8'))
        if actual!=experiments:raise ValueError('Model-only experiments are not reproducible')
        if gtfile.is_file():
            supervised=json.loads(gtfile.read_text(encoding='utf8'))
            if (supervised.get('status')!='EXPLORATORY_ONE_VIDEO_POSTHOC_NOT_HOLDOUT' or
                supervised.get('source_model_report_sha256')!=source_sha or
                set(supervised.get('fixed_variants',{}))!=set(PRESET_IDS)|{'V080_STRIDE_DERIVED_EVENTS'}):
                raise ValueError('Invalid exploratory comparison provenance')
        if dashboardfile.read_text(encoding='utf8')!=dashboard(experiments,supervised):
            raise ValueError('Dashboard not reproducible')
        return {'status':'REPRODUCIBLE_MODEL_ONLY_PRESETS_AND_PROVENANCE','candidate_count':len(PRESET_IDS)}
    _save(resultfile,experiments)
    if supervised:_save(gtfile,supervised)
    dashboardfile.write_text(dashboard(experiments,supervised),encoding='utf8')
    return {'status':'EXPLORATORY_POSTHOC_COMPLETE_NOT_HOLDOUT' if supervised else 'FROZEN_MODEL_ONLY_EXPERIMENTS',
            'candidate_count':len(PRESET_IDS),'reports_dir':str(out),
            'counts':{k:v['event_count'] for k,v in experiments['candidates'].items()}}


def main()->int:
    ap=argparse.ArgumentParser(description='Model-only frozen temporal postprocessing with optional post-hoc GT evaluation')
    ap.add_argument('--mode',choices=['model-only','posthoc','audit'],default='model-only')
    ap.add_argument('--video-id',default='P01_11')
    a=ap.parse_args()
    try:
        result=run(ROOT,a.video_id,a.mode)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError) as exc:
        print('V120_TEMPORAL_EXPERIMENT: BLOCKED',str(exc),file=sys.stderr);return 2
    print('V120_TEMPORAL_EXPERIMENT:',result['status'])
    print('CANDIDATES:',result['candidate_count'])
    if 'counts' in result:print('EVENT_COUNTS:',result['counts'])
    if 'reports_dir' in result:print('REPORTS:',result['reports_dir'])
    return 0

if __name__=='__main__':raise SystemExit(main())
