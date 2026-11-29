"""Generate a small SYNTHETIC local video only for codec/decoder regression tests."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'datasets/custom_videos/development/actionlens_smoke_30s.mp4')
    p.add_argument('--seconds',type=int,default=30)
    args=p.parse_args()
    if not 2<=args.seconds<=120:
        raise SystemExit('seconds must be 2-120')
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        raise SystemExit('FFmpeg missing. Install it, reopen terminal, retry.')
    out=args.output.resolve()
    if out.exists():
        print('SYNTHETIC_VIDEO: EXISTS; not overwritten:',out)
        return 0
    out.parent.mkdir(parents=True,exist_ok=True)
    # Generated test pattern, no real-world actions, not for ML training/evaluation.
    cmd=[ffmpeg,'-hide_banner','-nostdin','-loglevel','error','-f','lavfi','-i',
         f'testsrc2=size=320x180:rate=12:duration={args.seconds}',
         '-c:v','libx264','-preset','veryfast','-pix_fmt','yuv420p','-an',str(out)]
    result=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',errors='replace')
    if result.returncode:
        if out.exists():out.unlink()
        raise SystemExit(f'Failed to generate smoke video: {result.stderr[-700:]}')
    print('SYNTHETIC_VIDEO: CREATED',out)
    return 0
if __name__=='__main__':sys.exit(main())
