"""Post-hoc GT coverage diagnostic of frozen highlights; NEVER guides selection."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions, annotation_coverage
from actionlens.video_baseline import require_video_tools
from actionlens.video_probe import probe_video


def main()->int:
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',type=Path,default=ROOT/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P01/videos/P01_11.MP4')
    parser.add_argument('--baseline',type=Path,default=ROOT/'outputs/v030_baseline/P01_11_baseline.json')
    parser.add_argument('--candidate',type=Path,default=ROOT/'outputs/v060_generic_preview/P01_11_generic_preview.json')
    parser.add_argument('--split',choices=('validation','train'),default='validation')
    parser.add_argument('--out',type=Path,default=ROOT/'reports/v060/selection_comparison.json')
    a=parser.parse_args()
    try:
        ffmpeg,ffprobe=require_video_tools()
        metadata=probe_video(a.video,ffprobe)
        if metadata.get('probe_status')!='PROBED_UNVERIFIED':raise ValueError('Video probe failed')
        duration=float(metadata['duration_seconds']);video_id=a.video.stem
        baseline=json.loads(a.baseline.read_text(encoding='utf8'))
        candidate=json.loads(a.candidate.read_text(encoding='utf8'))
        if baseline['video_id']!=video_id or candidate['video_id']!=video_id:
            raise ValueError('Video ID differs among the media and highlight files')
        gtfile=ROOT/'datasets/epic_kitchens/annotations_source'/f'EPIC_100_{a.split}.csv'
        groundtruth=read_actions(gtfile,video_id)
        if not groundtruth:raise ValueError('No annotations for requested video')
        basic=annotation_coverage(groundtruth,baseline['highlights'],duration)
        alternative=annotation_coverage(groundtruth,candidate['highlights'],duration)
        keys=['gt_action_instance_coverage','distinct_pair_coverage','selected_fraction']
        delta={key:round(alternative[key]-basic[key],6) for key in keys}
        data={'release':'0.6.0','status':'POSTHOC_GROUND_TRUTH_OVERLAP_DIAGNOSTIC_ONLY',
              'video_id':video_id,'gt_split':a.split,'gt_instances':len(groundtruth),
              'baseline_source':str(a.baseline),'candidate_source':str(a.candidate),
              'baseline':{k:v for k,v in basic.items() if k!='action_details'},
              'candidate':{k:v for k,v in alternative.items() if k!='action_details'},
              'delta_candidate_minus_baseline':delta,
              'warning':'Post-hoc GT coverage of summaries, not action prediction mAP or human highlight F1. Do not tune on held-out P01_11.'}
        a.out.parent.mkdir(parents=True,exist_ok=True)
        temp=a.out.with_name(a.out.name+'.tmp');temp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8');temp.replace(a.out)
        print('V060_SELECTION_COMPARE: PASS (POST-HOC GT COVERAGE ONLY)')
        for metric,value in delta.items():print('DELTA:',metric,value)
        print('REPORT:',a.out)
        return 0
    except (ValueError,KeyError,TypeError,OSError, json.JSONDecodeError) as exc:
        print('V060_SELECTION_COMPARE: BLOCKED',str(exc),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
