"""Run a budget-filled Kinetics-only preview, preserving all earlier outputs."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.budgeted_selector_v070 import select_diverse_generic
from actionlens.video_baseline import require_video_tools,encode_highlights
from actionlens.video_probe import probe_video


def main()->int:
    parser=argparse.ArgumentParser()
    parser.add_argument('--predictions',type=Path,default=ROOT/'outputs/v050_pretrained/P01_11_r3d18_kinetics_predictions.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/v070_diverse_preview')
    parser.add_argument('--ratio',type=float,default=.15)
    parser.add_argument('--export-video',action='store_true')
    parser.add_argument('--allow-partial-debug',action='store_true')
    a=parser.parse_args()
    try:
        report=json.loads(a.predictions.read_text(encoding='utf-8'))
        video=Path(report['video_path'])
        if not video.is_file():raise FileNotFoundError(video)
        if video.stem != str(report.get('video_id','')):
            raise ValueError('Input video filename does not match prediction video_id')
        ffmpeg,ffprobe=require_video_tools()
        probe=probe_video(video,ffprobe)
        duration=float(probe['duration_seconds'])
        if abs(duration-float(report['duration_seconds']))>.10:
            raise ValueError('Video/prediction duration mismatch')
        selected=select_diverse_generic(report,ratio=a.ratio,allow_partial_debug=a.allow_partial_debug)
        out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
        stem=str(report['video_id']);
        if not stem or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in stem):
            raise ValueError('Unsafe output stem')
        output={'video_id':stem,'label':'UNCLASSIFIED_GENERIC_KINETICS','actions':[],
                'highlights':selected['highlights']}
        mp4=out/(stem+'_diverse_preview.mp4')
        diag={k:v for k,v in selected.items() if k!='highlights'}
        diag.update({'release':'0.7.0','source_video':str(video),'video_probe':probe,
                     'prediction_file':str(a.predictions),'prediction_sha256':hashlib.sha256(a.predictions.read_bytes()).hexdigest(),
                     'encoded_video':None,'encoded_probe':None})
        if a.export_video:
            encode_highlights(video,mp4,selected['highlights'],ffmpeg,audio=bool(probe.get('has_audio')))
            exported=probe_video(mp4,ffprobe)
            if exported.get('probe_status')!='PROBED_UNVERIFIED':raise ValueError('Export probe failed')
            diag['encoded_video']=str(mp4);diag['encoded_probe']=exported
        for target,data in ((out/(stem+'_diverse_preview.json'),output),
                            (out/(stem+'_diverse_preview_diagnostics.json'),diag)):
            tmp=target.with_name(target.name+'.tmp')
            tmp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8');tmp.replace(target)
        print('V070_DIVERSE_PREVIEW: PASS (GENERIC KINETICS ONLY)')
        print('SELECTED_SECONDS:',selected['selected_seconds'],'BUDGET:',selected['budget_seconds'])
        print('SEGMENTS:',len(selected['highlights']))
        print('OUTPUT_DIR:',out)
        return 0
    except (OSError,KeyError,TypeError,ValueError,RuntimeError) as ex:
        print('V070_DIVERSE_PREVIEW: BLOCKED',str(ex),file=sys.stderr)
        return 2
if __name__=='__main__':raise SystemExit(main())
