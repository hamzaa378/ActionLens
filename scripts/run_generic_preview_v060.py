"""Kinetics-400 inference ranking/preview. NO EPIC labels or challenge-ready claims."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.generic_preview import select_generic_windows, GenericPreviewError
from actionlens.video_baseline import require_video_tools,encode_highlights,VideoPipelineError
from actionlens.video_probe import probe_video


def main()->int:
    ap=argparse.ArgumentParser(description='Make a Kinetics-only preview from real R3D predictions; NOT EPIC recognition')
    ap.add_argument('--predictions',type=Path,default=ROOT/'outputs/v050_pretrained/P01_11_r3d18_kinetics_predictions.json')
    ap.add_argument('--video',type=Path,default=None)
    ap.add_argument('--output-dir',type=Path,default=ROOT/'outputs/v060_generic_preview')
    ap.add_argument('--ratio',type=float,default=.15)
    ap.add_argument('--allow-partial-debug',action='store_true')
    ap.add_argument('--export-video',action='store_true',help='Explicitly encode a new highlight MP4 (can take substantial time)')
    a=ap.parse_args()
    try:
        report=json.loads(a.predictions.read_text(encoding='utf-8'))
        if not isinstance(report,dict):raise GenericPreviewError('Report is not a JSON object')
        video= (a.video or Path(report['video_path'])).resolve()
        if not video.is_file():raise FileNotFoundError(f'Video not found: {video}')
        if a.video is not None and video.stem.lower()!=str(report.get('video_id','')).lower():
            raise GenericPreviewError('Video basename does not match prediction video_id')
        selected=select_generic_windows(report,ratio=a.ratio,allow_partial_debug=a.allow_partial_debug)
        ffmpeg,ffprobe=require_video_tools()
        probe=probe_video(video,ffprobe)
        if probe.get('probe_status')!='PROBED_UNVERIFIED':raise GenericPreviewError('Could not probe original video')
        if abs(float(probe['duration_seconds'])-float(report['duration_seconds']))>.1:
            raise GenericPreviewError('Prediction duration and video duration mismatch')
        outdir=a.output_dir.resolve();outdir.mkdir(parents=True,exist_ok=True)
        stem=report['video_id']; out_json=outdir/(stem+'_generic_preview.json')
        out_diag=outdir/(stem+'_generic_preview_diagnostics.json')
        out_mp4=outdir/(stem+'_generic_preview.mp4')
        payload={'video_id':stem,'label':'UNCLASSIFIED_GENERIC_KINETICS',
                 'actions':[], 'highlights':selected['highlights']}
        info={**{k:v for k,v in selected.items() if k!='highlights'},
              'release':'0.6.0','source_prediction_sha256':hashlib.sha256(a.predictions.read_bytes()).hexdigest(),
              'source_report':str(a.predictions.resolve()),'source_video':str(video),
              'source_probe':probe,'output_video':None,'export_probe':None}
        if a.export_video:
            if not selected['highlights']:raise GenericPreviewError('No highlights available to render')
            encode_highlights(video,out_mp4,selected['highlights'],ffmpeg,audio=bool(probe.get('has_audio')))
            exported=probe_video(out_mp4,ffprobe)
            if exported.get('probe_status')!='PROBED_UNVERIFIED':raise GenericPreviewError('Encoded preview could not be probed')
            info['output_video']=str(out_mp4);info['export_probe']=exported
        for path,data in ((out_json,payload),(out_diag,info)):
            temp=path.with_name(path.name+'.tmp')
            temp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8');temp.replace(path)
        print('V060_GENERIC_PREVIEW: PASS (NOT EPIC, NO GT USED)')
        print('INPUT_COMPLETE:',selected['input_complete'])
        print('HIGHLIGHT_SECONDS:',selected['selected_seconds'],'/',selected['budget_seconds'])
        print('OUTPUT_JSON:',out_json)
        if info['output_video']:print('HIGHLIGHT_MP4:',out_mp4)
        print('DIAGNOSTICS:',out_diag)
        return 0
    except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError,VideoPipelineError) as exc:
        print('V060_GENERIC_PREVIEW: BLOCKED',str(exc),file=sys.stderr)
        return 2
if __name__=='__main__':raise SystemExit(main())
