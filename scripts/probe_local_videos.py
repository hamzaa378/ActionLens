"""Inventory local user-acquired video files; no network, no file mutation."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from actionlens.video_probe import MEDIA_EXTS, probe_video

SOURCES = [
    ('epic_download', 'datasets/epic_kitchens/videos_download'),
    ('epic_manual', 'datasets/epic_kitchens/videos'),
    ('fpvsum', 'datasets/fpvsum/videos'),
    ('custom_dev', 'datasets/custom_videos/development'),
    ('custom_heldout', 'datasets/custom_videos/held_out'),
]


def inventory(root: Path, limit: int = 200, probe=probe_video, ffprobe_exe=None) -> dict:
    if not 1 <= limit <= 10000:
        raise ValueError('limit must be between 1 and 10000')
    root = root.resolve()
    ffprobe_exe = ffprobe_exe if ffprobe_exe is not None else shutil.which('ffprobe')
    matches = []
    for source, rel in SOURCES:
        folder = root / rel
        if folder.exists():
            for file in sorted(folder.rglob('*')):
                if file.is_file() and file.suffix.lower() in MEDIA_EXTS:
                    matches.append((source, file))
    matches.sort(key=lambda x: str(x[1]).lower())
    entries = []
    for source, file in matches[:limit]:
        item = {'source': source, 'path': str(file.relative_to(root)), 'size_bytes': file.stat().st_size}
        if ffprobe_exe:
            item.update(probe(file, ffprobe_exe))
        else:
            item['probe_status'] = 'FFPROBE_NOT_INSTALLED'
        entries.append(item)
    status = ('NO_VIDEO_FILES' if not matches else
              'FFPROBE_NOT_INSTALLED' if not ffprobe_exe else
              'PROBED_WITH_ERRORS' if any(r['probe_status'] != 'PROBED_UNVERIFIED' for r in entries) else
              'PROBED_UNVERIFIED')
    report = {'release': '0.3.0', 'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'status': status, 'ffprobe_available': bool(ffprobe_exe), 'video_files_found': len(matches),
              'video_files_inspected': len(entries), 'truncated': len(matches) > limit,
              'notes': 'ffprobe success verifies stream metadata only, not full decode or checksums',
              'entries': entries}
    out = root / 'reports'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'local_video_inventory.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    keys = ['source', 'path', 'size_bytes', 'probe_status', 'duration_seconds', 'width', 'height', 'avg_fps', 'video_codec', 'has_audio', 'error']
    with (out / 'local_video_inventory.csv').open('w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(entries)
    print(f'LOCAL_VIDEO_INVENTORY: {status} files={len(matches)} inspected={len(entries)}')
    print('REPORT:', out / 'local_video_inventory.json')
    if not ffprobe_exe:
        print('FFprobe optional for dataset metadata stage. Install FFmpeg before video ingestion.')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--limit', type=int, default=200)
    a = p.parse_args()
    try:
        inventory(a.root, a.limit)
    except (ValueError, OSError) as exc:
        print('LOCAL_VIDEO_INVENTORY_FAILED:', exc, file=sys.stderr)
        sys.exit(2)
