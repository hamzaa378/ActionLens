"""Read-only evidence audit for v0.9: full predictions, summary, MP4, comparison."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_selection_v090 import validate_full_windows
from actionlens.epic_tsm_v080 import write_json_atomic
from actionlens.video_probe import probe_video
import shutil


def acceptance(root:Path, *, video_id:str='P01_11', require_mp4:bool=True)->dict:
    a=root/f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json'
    b=root/f'outputs/v090_epic_highlights/{video_id}_epic_highlights.json'
    c=root/f'outputs/v090_epic_highlights/{video_id}_epic_highlights_diagnostics.json'
    d=root/f'outputs/v090_epic_highlights/{video_id}_epic_highlights.mp4'
    e=root/f'reports/v090/{video_id}_posthoc_comparison.json'
    predictions=json.loads(a.read_text(encoding='utf8'))
    rows,duration,full=validate_full_windows(predictions)
    if not full:raise ValueError('Full-video model predictions are missing')
    output=json.loads(b.read_text(encoding='utf8'))
    diag=json.loads(c.read_text(encoding='utf8'))
    evaluation=json.loads(e.read_text(encoding='utf8'))
    if output.get('video_id')!=video_id or output.get('label')!='UNKNOWN_VIDEO_CATEGORY':
        raise ValueError('Challenge output is misidentified')
    if evaluation.get('status')!='EXPLORATORY_POSTHOC_ONE_VIDEO_ONLY':
        raise ValueError('Expected non-oracle post-hoc comparison report')
    if diag.get('model_window_count')!=len(rows):raise ValueError('Model timeline mismatch')
    from actionlens.epic_actions import safe_intervals
    spans=safe_intervals(output['highlights'],duration)
    if sum(z-a for a,z in spans)>duration*.15+.0002:raise ValueError('JSON highlight budget exceeded')
    encoded_seconds=None
    if require_mp4:
        if not d.is_file():raise ValueError('Expected encoded MP4 missing')
        ffprobe=shutil.which('ffprobe')
        if not ffprobe:raise ValueError('FFprobe unavailable')
        movie=probe_video(d,ffprobe)
        if movie['probe_status']!='PROBED_UNVERIFIED':raise ValueError('Encoded MP4 failed probe')
        encoded_seconds=movie['duration_seconds']
        if encoded_seconds>duration*.15+.002:raise ValueError('Encoded MP4 exceeds strict 15% duration')
    return {'release':'0.9.0','status':'COMPLETE_FULL_EPIC_SELECTION_EVALUATION_AND_EXPORT' if require_mp4 else 'FULL_SELECTION_EVALUATION_NO_EXPORT',
            'video_id':video_id,'video_duration_seconds':duration,
            'source_window_count':len(rows),'selected_interval_count':len(spans),
            'selected_seconds':round(sum(z-a for a,z in spans),4),
            'encoded_seconds':encoded_seconds,'challenge_budget_seconds':round(duration*.15,4),
            'actions_count':len(output['actions']),
            'warning':'Technical acceptance only; video-level class and human highlight F1 are not implemented; action timestamps are approximate.'}


def main()->int:
    p=argparse.ArgumentParser();p.add_argument('--no-mp4',action='store_true')
    x=p.parse_args()
    try:
        r=acceptance(ROOT,require_mp4=not x.no_mp4)
        t=ROOT/'reports/v090/acceptance_gate.json';write_json_atomic(t,r)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print('V090_ACCEPTANCE: BLOCKED',str(exc),file=sys.stderr);return 2
    print('V090_ACCEPTANCE: PASS',r['status'])
    print('WINDOWS:',r['source_window_count'],'ACTIONS:',r['actions_count'])
    print('SELECTED:',r['selected_seconds'],'ENCODED:',r['encoded_seconds'],'BUDGET:',r['challenge_budget_seconds'])
    print('REPORT:',t)
    return 0
if __name__=='__main__':raise SystemExit(main())
