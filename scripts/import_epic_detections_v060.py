"""Import independent EPIC-model predictions and rank highlights; not model inference."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_bridge import load_epic_model_predictions,package_epic_predictions,PredictionProvenanceError
from actionlens.video_baseline import require_video_tools,encode_highlights,VideoPipelineError
from actionlens.video_probe import probe_video


def main()->int:
    p=argparse.ArgumentParser(description='EPIC MODEL OUTPUT importer. No GT used for predictions')
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--model-name',required=True)
    p.add_argument('--ratio',type=float,default=.15)
    p.add_argument('--label',default='UNKNOWN')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/v060_epic_model')
    p.add_argument('--export-video',action='store_true')
    a=p.parse_args()
    try:
        if not a.video.is_file():raise FileNotFoundError(a.video)
        ffmpeg,ffprobe=require_video_tools()
        media=probe_video(a.video,ffprobe)
        if media.get('probe_status')!='PROBED_UNVERIFIED':raise ValueError('Cannot probe source media')
        duration=float(media['duration_seconds']);video_id=a.video.stem
        rows,meta=load_epic_model_predictions(a.predictions,video_id=video_id,duration=duration,
                            checkpoint_sha256=a.checkpoint_sha256,model_name=a.model_name)
        folder=ROOT/'datasets/epic_kitchens/annotations_source'
        packaged=package_epic_predictions(rows,model_meta=meta,video_id=video_id,
                                duration=duration,ratio=a.ratio,label=a.label,
                                verb_classes=folder/'EPIC_100_verb_classes.csv',
                                noun_classes=folder/'EPIC_100_noun_classes.csv')
        out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
        ojson=out/(video_id+'_epic_actions.json')
        odiag=out/(video_id+'_epic_actions_diagnostics.json')
        if a.export_video:
            target=out/(video_id+'_epic_preview.mp4')
            encode_highlights(a.video,target,packaged['output']['highlights'],ffmpeg,audio=bool(media.get('has_audio')))
            exported=probe_video(target,ffprobe)
            if exported.get('probe_status')!='PROBED_UNVERIFIED':raise ValueError('Export could not be probed')
            packaged['diagnostic']['export_probe']=exported
            packaged['diagnostic']['highlight_mp4']=str(target)
        for file,payload in ((ojson,packaged['output']),(odiag,packaged['diagnostic'])):
            tmp=file.with_name(file.name+'.tmp');tmp.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf8');tmp.replace(file)
        print('V060_EPIC_IMPORT: PASS (EXTERNAL MODEL OUTPUT; INFERENCE NOT VERIFIED HERE)')
        print('MODEL_PREDICTIONS:',len(rows),'HIGHLIGHTS:',len(packaged['output']['highlights']))
        print('OUTPUT:',ojson)
        print('REPORT:',odiag)
        return 0
    except (OSError,ValueError,KeyError,TypeError,VideoPipelineError,json.JSONDecodeError) as exc:
        print('V060_EPIC_IMPORT: BLOCKED',str(exc),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
