"""v0.18 one-shot train-only recognition diagnostics and head-only TSM experiments.

Modes:
  atlas (safe TRAIN-only diagnostics), plan (freeze train clip sample list),
  audit (recompute both files), fit (one-shot CUDA head-only fine-tune),
  dev (one-shot P05/P06 comparison, no fitting or automatic selection).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import html
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.model_improvement_v180 import (
    ImprovementError, training_evidence, window_diagnosis, training_plan,
    verify_frozen_plan, native_head_train, native_head_development,
    write_once_json, frozen_protocol, digest_dict,
)
from actionlens.training_cohort_v160 import read_json, file_digest

OUT=Path('reports/v180')
ATLAS=OUT/'train_only_recognition_atlas.json'
PLAN=OUT/'tsm_head_training_plan.json'


def _page(atlas:dict,plan:dict)->str:
    css='body{font:15px/1.6 system-ui;background:#f5f7fb;color:#183047;max-width:1100px;margin:30px auto;padding:12px}main{background:white;border:1px solid #d7e0ea;border-radius:14px;padding:26px}table{width:100%;border-collapse:collapse}th,td{border-bottom:1px solid #dde5ee;text-align:left;padding:9px}th{background:#eaf1fa}.notice{color:#9a4118}code{font:13px Consolas,monospace}'
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in ('video_id','eligible','correct_pair','wrong_noun_only','wrong_verb_only','both_wrong','outside_top5','pair_agreement'))+'</tr>' for row in atlas['training_videos'])
    top=''.join(f'<tr><td>{html.escape(item["pair_confusion"])}</td><td>{item["windows"]}</td></tr>' for item in atlas['top_train_pair_confusions'][:20])
    b=''.join(f'<tr><td>{row["duration_group"]}</td><td>{row["eligible"]}</td><td>{row["pair_correct"]}</td><td>{row["pair_agreement"]}</td></tr>' for row in atlas['action_duration_strata'])
    return '<!doctype html><html lang="en"><meta charset="utf-8"><title>ActionLens v0.18 — Recognition diagnostics</title><style>'+css+'</style><main><h1>ActionLens · Train-only recognition error atlas</h1><p class="notice"><strong>Research diagnostic only.</strong> Official pretrained TSM was already trained on EPIC training data. No independent score or promotion is claimed.</p><p>Eligible train windows: <strong>'+str(atlas['train_eligible_windows'])+'</strong> · Correct pair: <strong>'+str(atlas['train_correct_windows'])+'</strong> · Outside top 5: <strong>'+str(atlas['train_outside_top5'])+'</strong>.</p><h2>Train participant error attribution</h2><table><tr><th>Video</th><th>Eligible</th><th>Correct</th><th>Wrong noun</th><th>Wrong verb</th><th>Both wrong</th><th>Outside top 5</th><th>Agreement</th></tr>'+rows+'</table><h2>Frequent class confusions</h2><table><tr><th>Predicted pair → Actual pair (class IDs)</th><th>Window count</th></tr>'+top+'</table><h2>Performance by action duration</h2><table><tr><th>Annotated action duration</th><th>Eligible</th><th>Correct</th><th>Agreement</th></tr>'+b+'</table><h2>Head-only experiment plan</h2><p>Frozen checkpoint and official source commit. Train videos: '+', '.join(v['video_id'] for v in plan['train_video_clips'])+'. <strong>'+str(sum(v['selected_count'] for v in plan['train_video_clips']))+'</strong> deterministically selected trimmed action clips over '+str(plan['epochs'])+' epochs; learning rate '+str(plan['lr'])+'.</p><p>Once authorized on Windows, only the final 397-class linear layer is updated in a separate file. The existing pretrained model, v0.9 highlights and v0.15 reranker remain untouched. P05/P06 are used solely for one-shot evaluation and are already inspected development participants.</p><p><code>Not validated natively on your GPU until you run the explicit CUDA command.</code></p></main></html>'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('atlas','plan','audit','fit','dev'),required=True)
    p.add_argument('--authorize',choices=('FIT','DEV'),default=None)
    args=p.parse_args()
    root=ROOT
    try:
        if args.mode=='atlas':
            _,reports=training_evidence(root)
            atlas=window_diagnosis(reports)
            proto=frozen_protocol(root)
            atlas['protocol_sha256']=file_digest(root/'datasets/manifests/actionlens_v150_locked_protocol.json')
            atlas['training_annotation_sha256']=file_digest(root/'datasets/epic_kitchens/annotations_source/EPIC_100_train.csv')
            write_once_json(root/ATLAS,atlas)
            print('V180_MODEL_IMPROVEMENT: TRAIN_ONLY_RECOGNITION_ERROR_ATLAS')
            print('TRAIN_ELIGIBLE:',atlas['train_eligible_windows'],'OUTSIDE_TOP5:',atlas['train_outside_top5'])
        elif args.mode=='plan':
            proto,reports=training_evidence(root)
            plan=training_plan(root,proto,reports)
            write_once_json(root/PLAN,plan)
            if not (root/ATLAS).is_file():raise ImprovementError('Generate TRAIN-only atlas before planning')
            atlas=read_json(root/ATLAS)
            expected=window_diagnosis(reports)
            for k,v in expected.items():
                if atlas.get(k)!=v:raise ImprovementError('Atlas no longer matches training predictions')
            page=root/OUT/'recognition_error_dashboard.html'
            content=_page(atlas,plan)
            if page.exists():
                if page.read_text(encoding='utf8')!=content:raise ImprovementError('Existing dashboard differs from frozen plan')
            else:page.write_text(content,encoding='utf8')
            print('V180_MODEL_IMPROVEMENT: TRAIN_ONLY_HEAD_PLAN_FROZEN')
            print('TRAIN_ACTION_CLIPS:',sum(x['selected_count'] for x in plan['train_video_clips']))
            print('NATIVE_TRAINING_DONE: False')
        elif args.mode=='audit':
            proto,reports=training_evidence(root)
            atlas=window_diagnosis(reports)
            plan=training_plan(root,proto,reports)
            atlas['protocol_sha256']=file_digest(root/'datasets/manifests/actionlens_v150_locked_protocol.json')
            atlas['training_annotation_sha256']=file_digest(root/'datasets/epic_kitchens/annotations_source/EPIC_100_train.csv')
            if read_json(root/ATLAS)!=atlas or read_json(root/PLAN)!=plan:
                raise ImprovementError('Atlas or frozen head-only plan has been modified')
            if (root/OUT/'recognition_error_dashboard.html').read_text(encoding='utf8')!=_page(atlas,plan):
                raise ImprovementError('HTML dashboard does not match inputs')
            print('V180_MODEL_IMPROVEMENT: ATLAS_AND_PLAN_REPRODUCIBLE')
        elif args.mode=='fit':
            if args.authorize!='FIT':raise ImprovementError('Explicit FIT authorization required')
            plan=read_json(root/PLAN)
            outcome=native_head_train(root,plan)
            print('V180_MODEL_IMPROVEMENT:',outcome['status'])
            print('CANDIDATE:',outcome['candidate_weight_path'])
            print('PRETRAINED_CHECKPOINT_UNCHANGED:',not outcome['production_model_modified'])
        else:
            if args.authorize!='DEV':raise ImprovementError('Explicit DEV authorization required')
            plan=read_json(root/PLAN)
            outcome=native_head_development(root,plan)
            print('V180_MODEL_IMPROVEMENT:',outcome['status'])
            print('MEAN_PARTICIPANT_DELTA_PAIR:',outcome['mean_participant_delta_pair_agreement'])
            print('MEAN_PARTICIPANT_DELTA_TEMPORAL_MAP:',outcome['mean_participant_delta_internal_temporal_map'])
        return 0
    except (ImprovementError,ValueError,KeyError,RuntimeError,FileNotFoundError,OSError,TypeError) as exc:
        print('V180_MODEL_IMPROVEMENT_BLOCKED:',str(exc),file=sys.stderr)
        return 2

if __name__=='__main__':raise SystemExit(main())
