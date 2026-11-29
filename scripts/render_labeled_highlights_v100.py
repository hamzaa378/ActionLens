"""Optional separate labeled preview. Never mutates the accepted v0.9 MP4."""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.video_probe import probe_video
from actionlens.evidence_v091 import audit
from actionlens.epic_selection_v090 import validate_full_windows
from actionlens.epic_tsm_v080 import write_json_atomic


def render(root:Path, video_id:str='P01_11')->dict:
    audit(root,video_id=video_id,require_complete=True,verify_movie=True)
    folder=root/'outputs/v100_object_labels'
    subtitle=folder/f'{video_id}_labeled_preview.srt'
    caption_report=folder/f'{video_id}_highlight_captions.json'
    source=root/f'outputs/v090_epic_highlights/{video_id}_epic_highlights.mp4'
    prediction=root/f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json'
    output=folder/f'{video_id}_labeled_preview.mp4'
    report=folder/f'{video_id}_labeled_preview_render_audit.json'
    if not subtitle.is_file() or not caption_report.is_file():
        raise ValueError('Run RUN_57 to build action/object captions before rendering')
    captions=json.loads(caption_report.read_text(encoding='utf8'))
    if captions['status']!='MODEL_PREDICTED_ACTION_OBJECT_CAPTIONS_NOT_BOUNDING_BOXES' or not captions['captions']:
        raise ValueError('Invalid/missing model captions')
    windows=json.loads(prediction.read_text(encoding='utf8'))
    _, duration, complete = validate_full_windows(windows)
    if not complete:
        raise ValueError('Complete EPIC model inference required')
    tool=shutil.which('ffmpeg');probe_tool=shutil.which('ffprobe')
    if not tool or not probe_tool:raise ValueError('FFmpeg and FFprobe required')
    capabilities=subprocess.run([tool,'-hide_banner','-filters'],capture_output=True,text=True,timeout=20)
    if capabilities.returncode or ' subtitles ' not in capabilities.stdout:
        raise ValueError('FFmpeg subtitles filter (libass) unavailable; SRT remains usable separately')
    orig=probe_video(source,probe_tool)
    if orig.get('probe_status')!='PROBED_UNVERIFIED':raise ValueError('Cannot probe accepted v0.9 movie')
    # Input video is already under the strict 15% budget. Keep its timestamp
    # sequence, audio, and no physical changes to the original video.
    name=subtitle.name
    if not name.isascii() or any(x in name for x in ':;\\\'"'):
        raise ValueError('Unsupported caption filename for FFmpeg filter')
    temp=folder/f'{video_id}_labeled_preview.partial.mp4'
    temp.unlink(missing_ok=True)
    cmd=[tool,'-nostdin','-hide_banner','-loglevel','error','-y',
         '-i',str(source.resolve()),'-vf',f'subtitles={name}',
         '-map','0:v:0','-map','0:a?','-c:v','libx264','-preset','veryfast',
         '-crf','21','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(temp.resolve())]
    try:
        subprocess.run(cmd,cwd=folder,check=True,timeout=900,capture_output=True,text=True)
        encoded=probe_video(temp,probe_tool)
        budget=duration*.15
        if encoded.get('probe_status')!='PROBED_UNVERIFIED':
            raise ValueError('Cannot verify labeled video output')
        if encoded['duration_seconds']>budget+.002:
            raise ValueError(f'Labeled video exceeds 15% source duration: {encoded["duration_seconds"]} > {budget}')
        if abs(encoded['duration_seconds']-orig['duration_seconds'])>.1:
            raise ValueError('Labeled video duration changed significantly from accepted MP4')
        temp.replace(output)
        details={'status':'SEPARATE_LABELED_VIDEO_VERIFIED_NOT_OBJECT_DETECTION',
                 'original_v090_video':str(source.resolve()),
                 'labeled_video':str(output.resolve()),
                 'captions_file':str(subtitle.resolve()),
                 'caption_count':captions['caption_count'],
                 'source_video_duration':duration,
                 'challenge_budget_seconds':round(budget,4),
                 'labeled_video_probe':encoded,'original_v090_probe':orig,
                 'bounding_boxes':False,'source_video_modified':False,
                 'note':'Video overlays are model-generated EPIC action/noun text; no object localization is implied.'}
        write_json_atomic(report,details)
        return details
    finally:
        temp.unlink(missing_ok=True)


def main()->int:
    p=argparse.ArgumentParser();p.add_argument('--video-id',default='P01_11')
    a=p.parse_args()
    try:status=render(ROOT,a.video_id)
    except (ValueError,RuntimeError,OSError,subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
        print('V100_LABELED_MP4: BLOCKED',str(exc),file=sys.stderr);return 2
    print('V100_LABELED_MP4: PASS (ACTION / OBJECT TEXT, NO SPATIAL BOXES)')
    print('VIDEO:',status['labeled_video'])
    print('ENCODED_SECONDS:',status['labeled_video_probe']['duration_seconds'])
    print('CAPTION_COUNT:',status['caption_count'])
    return 0
if __name__=='__main__':raise SystemExit(main())
