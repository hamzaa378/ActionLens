"""Post-hoc GT overlap comparison of three frozen summaries. Never used in inference."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions,annotation_coverage
from actionlens.foundation import find_epic_video
from actionlens.video_probe import probe_video
import shutil


def compare_three(root:Path, *, video_id:str='P01_11',duration:float|None=None,
                  candidate_paths:dict[str,Path]|None=None) -> dict:
    if candidate_paths is None:
        candidate_paths={
            'v030_motion_novelty':root/f'outputs/v030_baseline/{video_id}_baseline.json',
            'v060_kinetics_confidence':root/f'outputs/v060_generic_preview/{video_id}_generic_preview.json',
            'v070_diverse_kinetics':root/f'outputs/v070_diverse_preview/{video_id}_diverse_preview.json'}
    if duration is None:
        exe=shutil.which('ffprobe');video=find_epic_video(root,video_id)
        if not exe or not video:raise RuntimeError('FFprobe or original EPIC video not found')
        probe=probe_video(video,exe);duration=float(probe['duration_seconds'])
    gt_path=root/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv'
    gt=read_actions(gt_path,video_id)
    if not gt:raise ValueError('No action GT for validation video')
    reports={}
    for name,path in candidate_paths.items():
        obj=json.loads(path.read_text(encoding='utf-8'))
        if obj.get('video_id')!=video_id:raise ValueError('Video ID mismatch: '+name)
        diag=annotation_coverage(gt,obj['highlights'],duration)
        # Expose basic efficiency but never call this accuracy or normalize away differences in duration.
        sec=diag['selected_seconds'];n=diag['covered_gt_actions'];d=diag['covered_distinct_gt_pairs']
        reports[name]={'file':str(path),'selected_seconds':sec,
                       'selected_fraction':diag['selected_fraction'],
                       'gt_action_instance_overlap':diag['gt_action_instance_coverage'],
                       'gt_distinct_pair_overlap':diag['distinct_pair_coverage'],
                       'covered_gt_action_instances':n,
                       'covered_distinct_gt_pairs':d,
                       'gt_actions_overlapped_per_selected_minute':round(n/(sec/60),4) if sec else None}
    baseline=reports['v030_motion_novelty']
    diverse=reports['v070_diverse_kinetics']
    return {'release':'0.7.0','status':'POST_HOC_GT_COMPARISON_ONLY_NOT_MODEL_ACCURACY',
            'validation_video':video_id,'duration_seconds':duration,
            'gt_action_count':len(gt),'results':reports,
            'comparison':{'diverse_minus_baseline_instance_overlap':round(diverse['gt_action_instance_overlap']-baseline['gt_action_instance_overlap'],6),
                          'diverse_minus_baseline_distinct_pair_overlap':round(diverse['gt_distinct_pair_overlap']-baseline['gt_distinct_pair_overlap'],6)},
            'warnings':['Summaries have different durations unless selected_seconds matches; do not infer superior action selection from unbalanced comparisons.',
                        'No annotation information was used to select v0.7 highlights.',
                        'This single held-out video is a sanity check, not a model-selection or tuning split.',
                        'GT overlap is not action mAP, FPVSum highlight F1 or official Samsung evaluation.']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'reports/v070/three_way_coverage_comparison.json')
    a=parser.parse_args()
    try:
        report=compare_three(ROOT)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.out.with_name(a.out.name+'.tmp')
        tmp.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');tmp.replace(a.out)
        print('V070_THREE_WAY_COMPARE: PASS (POST-HOC GT ONLY)')
        for name,rec in report['results'].items():
            print(name,'seconds=',rec['selected_seconds'],'instance=',rec['gt_action_instance_overlap'],'pairs=',rec['gt_distinct_pair_overlap'])
        print('REPORT:',a.out)
        return 0
    except (OSError,KeyError,ValueError,RuntimeError,TypeError) as e:
        print('V070_THREE_WAY_COMPARE: BLOCKED',str(e),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
