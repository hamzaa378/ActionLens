"""Require ≥5 participant-disjoint new videos and frozen predictions before evaluation."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.multivideo_advanced_v140 import validate_locked_protocol,grouped_paired_summary,BASELINE,CANDIDATE
from actionlens.epic_actions import read_actions
from actionlens.epic_tsm_v080 import sha256_file,write_json_atomic
from actionlens.epic_selection_v090 import validate_full_windows
from actionlens.performance_advanced_v140 import frozen_sequence_candidate,_gt_alignment
from actionlens.action_eval import detection_metrics


def run(root:Path,manifest_path:Path)->dict:
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    records=validate_locked_protocol(manifest)
    rows=[]
    for rec in records:
        vid=rec['video_id'];fp=root/f'outputs/v080_epic_tsm/{vid}_tsm_windows.json'
        source_bytes=fp.read_bytes();digest=hashlib.sha256(source_bytes).hexdigest()
        if rec.get('prediction_sha256')!=digest:raise ValueError(f'Frozen prediction digest mismatch: {vid}')
        model=json.loads(source_bytes);windows,_,full=validate_full_windows(model)
        if not full or windows[0]['video_id']!=vid:raise ValueError('Not a complete video report')
        if not (root/'weights/epic100/tsm_rgb.ckpt').is_file() or sha256_file(root/'weights/epic100/tsm_rgb.ckpt')!=model['model']['checkpoint_sha256']:
            raise ValueError('Checkpoint not matching inference source')
        cand=frozen_sequence_candidate(model)
        gt=read_actions(root/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv',vid)
        if not gt:raise ValueError('No validation annotations for '+vid)
        aligned=[]
        for i,window in enumerate(model['raw_windows']):
            g,_=_gt_alignment(window,gt)
            if g is not None:aligned.append((i,g))
        if not aligned:raise ValueError('No eligible annotated windows')
        baseline_correct=sum((model['raw_windows'][i]['verb_class'],model['raw_windows'][i]['noun_class'])==(g.verb_class,g.noun_class) for i,g in aligned)/len(aligned)
        cand_correct=sum((cand['decoded_windows'][i]['verb_class'],cand['decoded_windows'][i]['noun_class'])==(g.verb_class,g.noun_class) for i,g in aligned)/len(aligned)
        base_map=detection_metrics(gt,model['event_predictions'])['mean_map']
        candidate_map=detection_metrics(gt,cand['candidate_events'])['mean_map']
        rows.append({'video_id':vid,'participant_id':rec['participant_id'],'prediction_sha256':digest,
                     'eligible_midpoint_windows':len(aligned),
                     'methods':{BASELINE:{'internal_map':base_map,'midpoint_pair_agreement':baseline_correct},
                                CANDIDATE:{'internal_map':candidate_map,'midpoint_pair_agreement':cand_correct}}})
    report=grouped_paired_summary(manifest,rows)
    report['protocol_sha256']=sha256_file(manifest_path)
    report['per_video']=rows
    out=root/'reports/v140/participant_disjoint_benchmark.json'
    write_json_atomic(out,report)
    return report


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',required=True,type=Path,help='Researcher-predeclared frozen protocol manifest')
    a=ap.parse_args()
    try:r=run(ROOT,a.manifest.resolve())
    except (ValueError,OSError,TypeError,KeyError,RuntimeError) as exc:
        print('V140_INDEPENDENT_BENCHMARK: BLOCKED',str(exc),file=sys.stderr);return 2
    print('V140_INDEPENDENT_BENCHMARK:',r['status'],'VIDEOS:',r['number_videos'],'GROUPS:',r['participant_groups'])
    return 0
if __name__=='__main__':raise SystemExit(main())
