"""v0.17: report-only development triage and train-participant LOPO ablations.

review -- no annotations opened, no training; train-lopo -- EPIC_100_train
annotations for P02/03/04 only; audit -- deterministic report replay.
"""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_tsm_v080 import sha256_file,write_json_atomic
from actionlens.epic_actions import read_actions
from actionlens.trainable_reranker_v150 import TrainingProtocolError,report_fingerprint
from actionlens.ml_diagnostics_v170 import development_review,lopo_train_participants
import learned_reranker_v150 as legacy


def _load(path:Path)->dict:
    obj=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj,dict):raise TrainingProtocolError('JSON object required')
    return obj


def _input_paths(root:Path,manifest:Path):
    # Require exact frozen local manifest and checkpoint; reuse v0.15 provenance.
    proto,splits,digest,ann=legacy._load_manifest(root,manifest)
    paths=legacy._paths(root,proto)
    return proto,splits,digest,ann,paths


def prepare_review(root:Path,manifest:Path)->dict:
    proto,splits,digest,ann,paths=_input_paths(root,manifest)
    if not paths['development'].is_file() or not paths['fit'].is_file() or not paths['weights'].is_file():
        raise TrainingProtocolError('Frozen v0.15 training and development reports required')
    # Evidence provenance MUST be valid; no development labels accessed here.
    fit=_load(paths['fit']);dev=_load(paths['development']);weights=_load(paths['weights'])
    if report_fingerprint(weights)!=dev.get('model_fingerprint') or report_fingerprint(weights)!=fit.get('artifact_fingerprint'):
        raise TrainingProtocolError('Frozen model/report fingerprints do not match')
    result=development_review(dev,fit)
    result['source_development_sha256']=sha256_file(paths['development'])
    result['source_fit_sha256']=sha256_file(paths['fit'])
    result['source_model_sha256']=sha256_file(paths['weights'])
    return result


def prepare_train_lopo(root:Path,manifest:Path)->dict:
    proto,splits,digest,ann,paths=_input_paths(root,manifest)
    if not ann.is_file():raise TrainingProtocolError('Official TRAIN annotations missing')
    data={}
    for entry in splits['train']:
        # _video verifies pinned original prediction SHA and strict checkpoint.
        report=legacy._video(root,entry,proto['checkpoint_sha256'])
        vid=entry['video_id'];pid=entry['participant_id']
        labels=read_actions(ann,vid)
        if not labels:raise TrainingProtocolError('Missing official training annotations for '+vid)
        if pid in data:raise TrainingProtocolError('LOPO requires one train video per participant')
        data[pid]=(report,labels)
    out=lopo_train_participants(data)
    out['protocol_sha256']=digest
    out['training_annotation_sha256']=sha256_file(ann)
    out['train_prediction_sha256']={row['video_id']:row['prediction_sha256'] for row in splits['train']}
    return out


def _html(review:dict)->str:
    r=review
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (v['video_id'],v['eligible'],v['baseline_correct'],v['candidate_correct'],v['corrected_errors'],v['introduced_errors'],v['delta_pair_agreement'],v['delta_internal_map'],v['delta_brier']))+'</tr>' for v in r['per_participant'])
    css='body{font:15px/1.55 system-ui;max-width:980px;margin:30px auto;padding:15px;background:#f5f7fb;color:#1a314a}main{background:white;padding:28px;border:1px solid #d8e1ea;border-radius:14px}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #dde4ed;padding:10px;text-align:left}th{background:#edf2f9}small{color:#52647c}b{font-size:21px}'
    return '<!doctype html><html lang="en"><meta charset="utf-8"><title>ActionLens v0.17 development evidence</title><style>'+css+'</style><main><h1>ActionLens v0.17 · Paired development review</h1><p><strong>NOT independent. No candidate promoted.</strong> Only two inspected participants. No development labels are opened by this dashboard.</p><p>Eligible windows: <b>'+str(r['eligible_windows'])+'</b> · Original correct-pair agreement: <b>'+str(r['pooled_original_pair_agreement'])+'</b> · Reranker: <b>'+str(r['pooled_candidate_pair_agreement'])+'</b> · Net corrections: <b>'+str(r['net_corrections'])+'</b></p><h2>Per-participant diagnostic</h2><table><tr><th>Video</th><th>Eligible</th><th>Base correct</th><th>Rerank correct</th><th>Fixed</th><th>New errors</th><th>Δ pair</th><th>Δ mAP</th><th>Δ Brier</th></tr>'+rows+'</table><h2>What to do next</h2><p>Inspect train-only P02/P03/P04 leave-one-participant-out ablations before adding any more learned postprocessing. Do not use P05/P06 to choose hyperparameters. Weak overall improvement suggests backbone recognition and temporal-boundary supervision need separate, rigorous experiments.</p><small>Protected v0.9.1 model/MP4 unchanged. Development metrics not official EPIC benchmark.</small></main></html>'


def _save_once(path:Path,data:str):
    if path.exists():
        if path.read_text(encoding='utf-8')!=data:
            raise TrainingProtocolError('Existing frozen report differs: '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(data,encoding='utf-8')


def _canonical(data:dict):return json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False)+'\n'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['review','train-lopo','audit'],required=True)
    parser.add_argument('--manifest',type=Path,default=ROOT/'datasets/manifests/actionlens_v150_locked_protocol.json')
    args=parser.parse_args()
    try:
        review=prepare_review(ROOT,args.manifest)
        folder=ROOT/'reports/v170'
        stem=review['source_protocol_sha256'][:16]
        review_fp=folder/f'development_review_{stem}.json'
        html_fp=folder/f'development_review_{stem}.html'
        if args.mode=='review':
            _save_once(review_fp,_canonical(review))
            _save_once(html_fp,_html(review))
            status='V170_DEVELOPMENT_REVIEW_FROZEN_NO_PROMOTION'
        elif args.mode=='train-lopo':
            cv=prepare_train_lopo(ROOT,args.manifest)
            _save_once(folder/f'train_only_lopo_{stem}.json',_canonical(cv))
            status='V170_TRAIN_ONLY_LOPO_ABLATIONS_FROZEN'
        else:
            if not review_fp.is_file() or not html_fp.is_file() or review_fp.read_text(encoding='utf-8')!=_canonical(review) or html_fp.read_text(encoding='utf-8')!=_html(review):
                raise TrainingProtocolError('Development review not reproducible')
            cv_fp=folder/f'train_only_lopo_{stem}.json'
            if not cv_fp.is_file() or cv_fp.read_text(encoding='utf-8')!=_canonical(prepare_train_lopo(ROOT,args.manifest)):
                raise TrainingProtocolError('Training-only LOPO not reproducible')
            status='V170_RESEARCH_DIAGNOSTICS_REPRODUCIBLE_NO_PROMOTION'
        print('V170_ML_DIAGNOSTICS:',status)
        print('REPORT_FOLDER:',folder)
        print('DEV_PARTICIPANTS:',review['participant_groups'],'NET_CORRECTIONS:',review['net_corrections'])
        return 0
    except (ValueError,KeyError,TypeError,RuntimeError,OSError,OverflowError) as exc:
        print('V170_ML_DIAGNOSTICS_BLOCKED:',str(exc),file=sys.stderr)
        return 2
if __name__=='__main__':raise SystemExit(main())
