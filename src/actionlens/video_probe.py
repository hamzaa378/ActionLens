"""Read-only FFprobe metadata. A valid probe is NOT a full media integrity test."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess

MEDIA_EXTS = {'.mp4', '.mov', '.mkv'}


def summarize_ffprobe(payload: dict) -> dict:
    streams = payload.get('streams', [])
    v = next((s for s in streams if s.get('codec_type') == 'video'), None)
    if v is None:
        raise ValueError('No video stream in media file')
    fmt = payload.get('format', {})
    duration = float(fmt.get('duration') or v.get('duration') or 0)
    if not (0 < duration < 1e9):
        raise ValueError('Invalid or missing duration')
    fps_string = v.get('avg_frame_rate') or v.get('r_frame_rate') or '0/1'
    try:
        n, d = (float(s) for s in fps_string.split('/')) if '/' in fps_string else (float(fps_string), 1)
        fps = n / d if d != 0 else None
    except (ValueError, TypeError, ZeroDivisionError):
        fps = None
    return {
        'duration_seconds': round(duration, 3),
        'width': int(v.get('width') or 0),
        'height': int(v.get('height') or 0),
        'avg_fps': round(fps, 3) if fps and fps > 0 else None,
        'video_codec': v.get('codec_name'),
        'has_audio': any(s.get('codec_type') == 'audio' for s in streams),
        'video_stream_count': sum(s.get('codec_type') == 'video' for s in streams),
        'probe_status': 'PROBED_UNVERIFIED',
    }


def probe_video(media: Path, ffprobe: str = 'ffprobe', timeout: int = 30) -> dict:
    cmd = [ffprobe, '-v', 'error', '-show_entries',
           'format=duration,size,format_name:stream=index,codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,duration',
           '-of', 'json', str(media)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                                errors='replace', timeout=timeout)
        if result.returncode:
            raise ValueError((result.stderr or 'ffprobe failed').strip()[-350:])
        return summarize_ffprobe(json.loads(result.stdout))
    except (OSError, subprocess.TimeoutExpired, ValueError, json.JSONDecodeError) as error:
        return {'probe_status': 'PROBE_FAILED', 'error': str(error)[-400:]}
