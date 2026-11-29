"""v0.13 exploratory error taxonomy and strict reproducibility audit.

Annotation data are read only within this dedicated post-hoc script, not in
inference, model selection or the 15%-budgeted highlight generation pipeline.
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions,read_class_map
from actionlens.epic_tsm_v080 import write_json_atomic
from actionlens.temporal_error_audit_v130 import all_methods, METHODS, THRESHOLDS
from temporal_experiments_v120 import verified_model,build_report,comparison


def _h(s):return html.escape(str(s),quote=True)


def _labels(root:Path)->tuple[dict,dict]:
    folder=root/'datasets/epic_kitchens/annotations_source'
    verbs=read_class_map(folder/'EPIC_100_verb_classes.csv')
    nouns=read_class_map(folder/'EPIC_100_noun_classes.csv')
    return ({k:v['key'] for k,v in verbs.items()}, {k:v['key'] for k,v in nouns.items()})


def dashboard(audit:dict,verbs:dict,nouns:dict)->str:
    if audit.get('status')!='ONE_VIDEO_EXPLORATORY_ERROR_TAXONOMY_NOT_HELDOUT':
        raise ValueError('Only posthoc error-audit output can be rendered')
    short={'V080_STRIDE_DERIVED_EVENTS':'Original stride',
           'V120_RECALL_TOP5_CONSENSUS':'Recall consensus',
           'V120_PRECISION_TOP5_CONSENSUS':'Precision consensus'}
    header=('<!doctype html><html lang="en"><head><meta charset="utf-8">'
      '<meta name="viewport" content="width=device-width,initial-scale=1">'
      '<title>ActionLens v0.13 · Temporal error review</title>'
      '<style>body{font:15px/1.6 system-ui;margin:0;background:#f3f6fa;color:#1a314a}'
      'main{max-width:1160px;margin:35px auto;padding:0 20px}'
      'section{padding:24px;background:white;border:1px solid #d9e1ea;border-radius:14px;margin:20px 0}'
      'table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #e1e8f0;text-align:left;vertical-align:top}'
      'th{background:#eff4fb}small{color:#587086}.scroll{overflow-x:auto}'
      '.warn{font-weight:600}.tight{font-size:12px}a{color:#235bbb}'
      'details{margin:14px 0}summary{cursor:pointer;font-weight:600}</style></head><body><main>')
    parts=[header,'<h1>ActionLens · Temporal error taxonomy</h1>',
      '<p>Video '+_h(audit['video_id'])+' · Three frozen methods · Ground truth used for diagnosis only. '
      '<strong>No automatic winner selection.</strong></p>',
      '<section><h2>F1 versus temporal mAP</h2><p>Some filters improve loose-overlap precision but hurt strict-overlap recognition or confidence-ranked AP. '
      'These are not proven generalization gains.</p><div class="scroll"><table><thead><tr>'
      '<th>Frozen method</th><th>Intervals</th><th>Internal mAP</th><th>F1 @ 0.1</th><th>F1 @ 0.3</th><th>F1 @ 0.5</th></tr></thead><tbody>']
    for name in METHODS:
        m=audit['methods'][name];by={r['tiou']:r for r in m['thresholds']}
        parts.append('<tr><td>'+_h(short.get(name,name))+'</td><td>'+_h(m['source_events'])+'</td><td>'+_h(f"{100*m['internal_map']:.2f}%")+'</td>'+
                     ''.join('<td>'+_h(f"{100*by[t]['f1']:.2f}%")+'</td>' for t in THRESHOLDS)+'</tr>')
    parts.append('</tbody></table></div></section>')
    for name in METHODS:
        parts.append('<section><h2>'+_h(short.get(name,name))+'</h2>')
        for t in THRESHOLDS:
            r=next(x for x in audit['methods'][name]['thresholds'] if x['tiou']==t)
            fp=r['false_positive_reasons'];fn=r['false_negative_reasons']
            parts.append('<details'+(' open' if t==0.3 else '')+'><summary>IoU '+_h(t)+
               ' — TP '+_h(r['true_positives'])+' / FP '+_h(r['false_positives'])+' / FN '+_h(r['false_negatives'])+'</summary>')
            parts.append('<div class="scroll"><table><tr><th>False-positive explanation</th><th>Count</th></tr>')
            for reason,n in sorted(fp.items(),key=lambda x:(-x[1],x[0])):
                parts.append('<tr><td>'+_h(reason.replace('_',' '))+'</td><td>'+_h(n)+'</td></tr>')
            parts.append('</table><table><tr><th>Missed-action explanation</th><th>Count</th></tr>')
            for reason,n in sorted(fn.items(),key=lambda x:(-x[1],x[0])):
                parts.append('<tr><td>'+_h(reason.replace('_',' '))+'</td><td>'+_h(n)+'</td></tr>')
            b=r['matched_boundary_errors_seconds']
            parts.append('</table></div><p>Mean absolute start/end boundary errors among matched detections: '
                +_h(b['mean_start_absolute_error'])+'s / '+_h(b['mean_end_absolute_error'])+'s.</p>')
            details=audit['review_details'][name][str(t)]
            samples=sorted(details['false_positives'],key=lambda p:(-p['confidence'],p['start']))[:16]
            parts.append('<h3>High-confidence false-positive examples</h3><p class="tight">For manual review only; these examples were chosen by confidence, not by evaluation improvement potential.</p>')
            parts.append('<div class="scroll"><table><thead><tr><th>Start–end</th><th>Predicted action / object</th><th>Top-1 score</th><th>Reason</th><th>Nearest GT overlap</th></tr></thead><tbody>')
            for p in samples:
                namepair=verbs.get(p['verb_class'],f"verb#{p['verb_class']}")+' / '+nouns.get(p['noun_class'],f"noun#{p['noun_class']}")
                parts.append('<tr><td>'+_h(f"{p['start']:.1f}–{p['end']:.1f}s")+'</td><td>'+_h(namepair)+'</td><td>'+_h(f"{p['confidence']:.3f}")+'</td><td>'+_h(p['reason'].replace('_',' '))+'</td><td>'+_h(p['nearest_gt_iou'])+'</td></tr>')
            parts.append('</tbody></table></div></details>')
        parts.append('</section>')
    parts.append('<section><h2>Validity restrictions</h2><p>Do not tune score thresholds, choose a candidate, or claim generalization using this repeatedly inspected video. '
                 'A predicted event overlapping no labeled action is not automatically proof that no real action occurred. '
                 'Object names come from EPIC noun classes, not bounding-box detection. The accepted highlight MP4 is unchanged.</p></section>')
    parts.append('</main></body></html>')
    return ''.join(parts)


def _sha(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()


def compute(root:Path,video_id:str)->tuple[dict,str]:
    model,source_sha=verified_model(root,video_id)
    experiments=build_report(model,source_sha)
    gtfile=root/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv'
    gt=read_actions(gtfile,video_id)
    # Full re-evaluation of previous v0.12 report: do not trust saved scores blindly.
    recomputed=comparison(model,experiments,gt)
    prior_path=root/f'reports/v120/{video_id}_exploratory_temporal_comparison.json'
    if not prior_path.is_file():raise ValueError('Run the v0.12 post-hoc comparison before error taxonomy')
    previous=json.loads(prior_path.read_text(encoding='utf8'))
    if previous!=recomputed:raise ValueError('v0.12 comparison changed or cannot be reproduced; blocked')
    baseline=model['event_predictions'];duration=float(model['model']['video_duration'])
    data=all_methods(gt,baseline,experiments['candidates'],video_id=video_id,duration=duration)
    # Independent invariants tie taxonomy to v0.12 printed comparison.
    for name in METHODS:
        previous_method=recomputed['fixed_variants'][name]
        for r in data['methods'][name]['thresholds']:
            expected=previous_method['prf_by_iou'][str(r['tiou'])]
            if (r['true_positives'],r['false_positives'],r['false_negatives']) != (expected['tp'],expected['fp'],expected['fn']):
                raise ValueError(f'Classification audit contradicts v0.12 counts: {name}')
    for name in METHODS:
        data['methods'][name]['internal_map']=recomputed['fixed_variants'][name]['internal_map']
    data.update({'source_model_report_sha256':source_sha,'checkpoint_sha256':model['model']['checkpoint_sha256'],
      'source_annotations_sha256':_sha(gtfile),'source_v120_comparison_sha256':_sha(prior_path),
      'output_used_for_highlight_selection':False,'official_metric_claim':False})
    verbs,nouns=_labels(root)
    return data,dashboard(data,verbs,nouns)


def run(root:Path,video_id:str,mode:str)->dict:
    if not video_id or any(x not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_' for x in video_id):
        raise ValueError('Unsafe video identifier')
    data,web=compute(root,video_id)
    out=root/'reports/v130';out.mkdir(parents=True,exist_ok=True)
    report=out/f'{video_id}_temporal_error_taxonomy.json'
    page=out/f'{video_id}_temporal_error_review.html'
    if mode=='audit':
        if json.loads(report.read_text(encoding='utf8'))!=data or page.read_text(encoding='utf8')!=web:
            raise ValueError('v0.13 evidence does not reproduce from source and ground truth')
        return {'status':'REPRODUCIBLE_POSTHOC_ERRORS_WITH_FROZEN_V120_SCORES','report':str(report)}
    write_json_atomic(report,data);page.write_text(web,encoding='utf8')
    return {'status':'EXPLORATORY_ERROR_TAXONOMY_GENERATED_NOT_HOLDOUT','report':str(report),'page':str(page)}


def main()->int:
    p=argparse.ArgumentParser(description='Posthoc error taxonomy for frozen v0.12 methods; never alters TSM')
    p.add_argument('--video-id',default='P01_11')
    p.add_argument('--mode',choices=['generate','audit'],default='generate')
    a=p.parse_args()
    try:result=run(ROOT,a.video_id,a.mode)
    except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError) as e:
        print('V130_ERROR_AUDIT: BLOCKED:',str(e),file=sys.stderr);return 2
    print('V130_ERROR_AUDIT:',result['status'])
    print('REPORT:',result['report'])
    if result.get('page'):print('HTML:',result['page'])
    return 0

if __name__=='__main__':raise SystemExit(main())
