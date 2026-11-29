"""Evaluate external model-generated prediction JSONL without inventing a model."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions
from actionlens.action_eval import load_predictions,detection_metrics
from actionlens.foundation import find_epic_video
from actionlens.video_probe import probe_video
import shutil


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--video-id',default='P01_11')
    p.add_argument('--split',choices=['train','validation'],default='validation')
    p.add_argument('--duration',type=float)
    p.add_argument('--out',type=Path,default=ROOT/'reports/v040/action_prediction_metrics.json')
    a=p.parse_args()
    try:
        duration=a.duration
        if duration is None:
            video=find_epic_video(ROOT,a.video_id)
            exe=shutil.which('ffprobe')
            if not video or not exe:raise RuntimeError('Original video and FFprobe required unless --duration is specified')
            info=probe_video(video,exe)
            if info.get('probe_status')!='PROBED_UNVERIFIED':raise RuntimeError('FFprobe failed')
            duration=float(info['duration_seconds'])
        gt=read_actions(ROOT/'datasets/epic_kitchens/annotations_source'/f'EPIC_100_{a.split}.csv',a.video_id)
        preds=load_predictions(a.predictions,a.video_id,duration)
        report={'video_id':a.video_id,'split':a.split,'prediction_file':str(a.predictions),
                'metrics':detection_metrics(gt,preds),'source':'EXTERNAL_MODEL_PREDICTIONS_NOT_SYNTHETIC_GT'}
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print('ACTION_PREDICTION_EVALUATION: PASS (internal single-video mAP, NOT official challenge metric)')
        print('PREDICTIONS:',len(preds),'GT:',len(gt),'mAP:',report['metrics']['mean_map'])
        print('REPORT:',a.out)
        return 0
    except (ValueError,FileNotFoundError,RuntimeError,KeyError) as exc:
        print('ACTION_PREDICTION_EVALUATION: FAIL',exc,file=sys.stderr)
        return 2
if __name__=='__main__':sys.exit(main())
