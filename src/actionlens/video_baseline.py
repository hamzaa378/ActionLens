"""No-ML ActionLens v0.3.0 video ingestion/preview baseline.

Requires FFmpeg and FFprobe executables. Outputs are NOT action-aware challenge
submissions; the deliberately unclassified label and empty actions make that clear.
Original user media is read only. The output is a newly rendered local video.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .video_probe import probe_video

PTS_RE = re.compile(r'\bpts_time:\s*(-?\d+(?:\.\d+)?)')


class VideoPipelineError(RuntimeError):
    pass


@dataclass(frozen=True)
class FrameSample:
    timestamp: float
    grayscale: bytes


def require_video_tools() -> tuple[str, str]:
    ffmpeg, ffprobe = shutil.which('ffmpeg'), shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:
        raise VideoPipelineError('FFmpeg/FFprobe not found on PATH. Install Gyan.FFmpeg, open a NEW terminal, and retry.')
    return ffmpeg, ffprobe


def _run(command: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoPipelineError(f'Process failed or timed out: {exc}') from exc
    if result.returncode:
        tail = result.stderr.decode('utf-8', errors='replace')[-1400:]
        raise VideoPipelineError(f'FFmpeg returned {result.returncode}: {tail}')
    return result


def decode_gray_samples(path: Path, ffmpeg: str, *, fps: float = 1.0,
                        width: int = 64, height: int = 36,
                        max_samples: int = 2000) -> list[FrameSample]:
    """Sample grayscale frames with FFmpeg and use filter log PTS, not assumed CFR input times."""
    if not (0.25 <= fps <= 2.0) or width < 8 or height < 8 or width * height > 25000:
        raise ValueError('Invalid sample settings')
    size = width * height
    vf = f'fps=fps={fps:g}:start_time=0,scale={width}:{height},format=gray,showinfo'
    cmd = [ffmpeg, '-hide_banner', '-nostdin', '-loglevel', 'info', '-i', str(path),
           '-map', '0:v:0', '-an', '-vf', vf, '-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1']
    result = _run(cmd)
    if not result.stdout or len(result.stdout) % size:
        raise VideoPipelineError('Decoded output has missing or partial grayscale frames')
    n = len(result.stdout) // size
    if n > max_samples:
        raise VideoPipelineError(f'Too many sampled frames ({n}); decrease sample fps')
    times = [float(x) for x in PTS_RE.findall(result.stderr.decode('utf-8', errors='replace'))]
    # Capture group structure currently returns a string for the full match only.
    if len(times) != n or any(not math.isfinite(t) for t in times):
        raise VideoPipelineError(f'FFmpeg sample timestamp/frame mismatch: pts={len(times)} decoded={n}')
    if any(a >= b for a, b in zip(times, times[1:])):
        raise VideoPipelineError('Sampled frame timestamps are not strictly increasing')
    return [FrameSample(max(0.0, t), result.stdout[i * size:(i+1) * size]) for i, t in enumerate(times)]


def mean_difference(a: bytes, b: bytes) -> float:
    if len(a) != len(b) or not a:
        raise ValueError('Frame sizes mismatch')
    return sum(abs(x-y) for x, y in zip(a, b)) / (len(a)*255.0)


def score_frames(frames: list[FrameSample]) -> list[dict[str, float]]:
    scores: list[dict[str, float]] = []
    for i, frame in enumerate(frames):
        motion = mean_difference(frames[i-1].grayscale, frame.grayscale) if i else 0.0
        reference = frames[max(0,i-5)].grayscale
        novelty = mean_difference(reference, frame.grayscale) if i else 0.0
        scores.append({'time':frame.timestamp,'motion':motion,'novelty':novelty,'score':round(0.65*novelty+0.35*motion,6)})
    return scores


def make_candidates(scores: list[dict[str,float]], duration: float, window: float = 4., stride: float = 2.) -> list[dict[str,float]]:
    if duration <= 0 or window <= 0 or stride <= 0:
        raise ValueError('Invalid segmentation parameters')
    windows=[]
    start=0.0
    while start < duration - 1e-8:
        end=min(start+window,duration)
        in_window=[s['score'] for s in scores if start <= s['time'] < end]
        # Mean and max combine sustained activity and brief events.
        rank=(0.6*sum(in_window)/len(in_window)+0.4*max(in_window)) if in_window else 0.0
        windows.append({'start':round(start,4),'end':round(end,4),'importance':round(rank,6)})
        start += stride
        if len(windows)>15000:
            raise ValueError('Excessive window count')
    return windows


def choose_highlights(candidates: list[dict[str,float]], duration: float,
                      ratio: float = 0.15, max_segments: int = 30) -> list[dict[str,float]]:
    if not (0 < ratio <= 0.3) or duration <= 0 or max_segments < 1:
        raise ValueError('Invalid highlight selection settings')
    budget = duration*ratio
    chosen=[]
    remaining=budget
    eps=1e-6
    for row in sorted(candidates, key=lambda x:(-x['importance'],x['start'])):
        if remaining <= eps or len(chosen) >= max_segments:
            break
        start, end = float(row['start']),float(row['end'])
        if not (0 <= start < end <= duration+eps):
            continue
        if any(start < x['end']-eps and end > x['start']+eps for x in chosen):
            continue
        length = min(end-start,remaining)
        if length < 0.25:
            continue
        chosen.append({'start':round(start,4),'end':round(start+length,4),
                       'importance':float(row['importance'])})
        remaining -= length
    return sorted(chosen, key=lambda x:x['start'])


def encode_highlights(src: Path, dst: Path, segments: list[dict[str,float]], ffmpeg: str,
                      *, audio: bool = False) -> None:
    if not segments:
        raise VideoPipelineError('No highlight intervals selected')
    if src.resolve() == dst.resolve():
        raise VideoPipelineError('Refusing to replace original video')
    dst.parent.mkdir(parents=True, exist_ok=True)
    parts=[]
    concat_inputs=[]
    for i, s in enumerate(segments):
        start, end=s['start'],s['end']
        parts.append(f'[0:v:0]trim=start={start:.4f}:end={end:.4f},setpts=PTS-STARTPTS,format=yuv420p[v{i}]')
        if audio:
            parts.append(f'[0:a:0]atrim=start={start:.4f}:end={end:.4f},asetpts=PTS-STARTPTS[a{i}]')
            concat_inputs.append(f'[v{i}][a{i}]')
        else:
            concat_inputs.append(f'[v{i}]')
    parts.append(''.join(concat_inputs) + f'concat=n={len(segments)}:v=1:a={1 if audio else 0}'
                 + ('[ov][oa]' if audio else '[ov]'))
    command=[ffmpeg,'-hide_banner','-nostdin','-y','-loglevel','error','-i',str(src),
             '-filter_complex',';'.join(parts),'-map','[ov]']
    if audio:
        command += ['-map','[oa]','-c:a','aac','-b:a','128k']
    else:
        command += ['-an']
    command += ['-c:v','libx264','-preset','veryfast','-crf','24','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(dst)]
    try:
        _run(command)
    except Exception:
        # Never leave a half-written output that could be mistaken for success.
        if dst.is_file():
            dst.unlink()
        raise


def summarize(src: Path, output_dir: Path, *, ratio: float = 0.15,
              sample_fps: float = 1.0) -> dict[str, Any]:
    if not src.is_file():
        raise VideoPipelineError(f'Input file is missing: {src}')
    if src.suffix.lower() not in {'.mp4','.mov','.mkv'}:
        raise VideoPipelineError('Unsupported media extension')
    ffmpeg,ffprobe=require_video_tools()
    media=probe_video(src,ffprobe)
    if media.get('probe_status') != 'PROBED_UNVERIFIED':
        raise VideoPipelineError(f'FFprobe input failed: {media.get("error") or "invalid media"}')
    duration=float(media['duration_seconds'])
    if not (1 <= duration <= 3600):
        raise VideoPipelineError('Expected video duration between 1 second and 60 minutes')
    if not (0 < ratio <= .3):
        raise VideoPipelineError('Highlight ratio must be between 0 and 0.3')
    sampled=decode_gray_samples(src,ffmpeg,fps=sample_fps)
    if not sampled:
        raise VideoPipelineError('No decoded frames')
    frame_scores=score_frames(sampled)
    candidates=make_candidates(frame_scores,duration)
    segments=choose_highlights(candidates,duration,ratio)
    if not segments:
        raise VideoPipelineError('No valid highlights generated')
    output_dir.mkdir(parents=True,exist_ok=True)
    stem=re.sub(r'[^A-Za-z0-9_.-]','_',src.stem)[:90]
    out_video=output_dir / f'{stem}_baseline_highlights.mp4'
    out_json=output_dir / f'{stem}_baseline.json'
    out_report=output_dir / f'{stem}_baseline_diagnostics.json'
    encode_highlights(src,out_video,segments,ffmpeg,audio=bool(media.get('has_audio')))
    output_probe=probe_video(out_video,ffprobe)
    if output_probe.get('probe_status') != 'PROBED_UNVERIFIED':
        raise VideoPipelineError('Exported video failed FFprobe validation')
    used=sum(s['end']-s['start'] for s in segments)
    expected_budget=duration*ratio
    if used>expected_budget+0.001:
        raise VideoPipelineError('Budget compliance check failed')
    # This is a sampling/novelty MVP, NOT action-aware. The label makes that explicit.
    payload={'video_id':src.stem,'label':'UNCLASSIFIED_BASELINE', 'actions':[],
             'highlights':segments}
    diagnostics={'release':'0.3.0','status':'BASELINE_ONLY_NOT_CHALLENGE_READY',
                 'source':str(src),'source_probe':media,'export_probe':output_probe,
                 'sample_fps':sample_fps,'sample_count':len(sampled),
                 'first_sample_pts':sampled[0].timestamp,'last_sample_pts':sampled[-1].timestamp,
                 'segments_count':len(segments),'highlight_seconds_selected':round(used,4),
                 'budget_seconds':round(expected_budget,4),'duration_ratio':ratio,
                 'explanatory_note':'No action recognition or supported category prediction in this release. Output JSON is NOT valid for final challenge evaluation.'}
    out_json.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    out_report.write_text(json.dumps(diagnostics,indent=2)+'\n',encoding='utf-8')
    return {'video':out_video,'json':out_json,'report':out_report,'diagnostics':diagnostics}
