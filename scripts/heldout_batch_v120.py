"""Optional frozen multi-video batch (requires 5+ previously uninspected videos)."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions
from actionlens.epic_tsm_v080 import write_json_atomic
from actionlens.multivideo_eval_v120 import verify_manifest,aggregate_per_video
from actionlens.action_eval import detection_metrics
from temporal_experiments_v120 import verified_model,build_report,comparison


def run(manifest_path:Path):
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    participants=verify_manifest(manifest)
    source_annotations=ROOT/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv'
    rows=[];evidence=[]
    for r in participants:
        video_id=r['video_id']
        model,digest=verified_model(ROOT,video_id)
        gt=read_actions(source_annotations,video_id)
        if not gt:raise ValueError(f'No official annotated actions for {video_id}')
        experiment=build_report(model,digest)
        comparison_report=comparison(model,experiment,gt)
        rows.append({'video_id':video_id,'methods':{name:metrics['internal_map'] for name,metrics in comparison_report['fixed_variants'].items()}})
        evidence.append({'video_id':video_id,'model_report_sha256':digest,
                         'checkpoint_sha256':model['model']['checkpoint_sha256'],
                         'gt_instances':len(gt), 'participant_id':r['participant_id']})
    results=aggregate_per_video(manifest,rows)
    results['input_provenance']=evidence
    out=ROOT/'reports/v120/heldout_batch_diagnostics.json'
    write_json_atomic(out,results)
    return out,results


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    args=p.parse_args()
    try:
        path=Path(args.manifest).resolve();res,data=run(path)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError) as e:
        print('V120_MULTI_VIDEO: BLOCKED',str(e),file=sys.stderr);return 2
    print('V120_MULTI_VIDEO:',data['status'],'VIDEOS:',data['video_count'],'PARTICIPANTS:',data['participant_groups'])
    print('REPORT:',res)
    return 0

if __name__=='__main__':raise SystemExit(main())
