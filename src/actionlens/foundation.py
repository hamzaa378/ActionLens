"""No third-party dependencies: canonical project paths and annotation checks."""
from __future__ import annotations
import csv
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_ID_RE = re.compile(r"^P\d{2}_\d{2,3}$")


def resolve_root(root=None):
    return Path(root).resolve() if root is not None else PROJECT_ROOT


def valid_video_id(value: str) -> bool:
    return bool(VIDEO_ID_RE.fullmatch(value.strip()))


def read_epic_annotations(path: Path) -> dict[str, dict]:
    """Return validated video metadata from EPIC_100_validation.csv.

    Metadata are annotation-derived; durations are maximum action stop times,
    not guaranteed media durations. Ignore malformed rows but reject absent columns.
    """
    if not path.is_file():
        raise FileNotFoundError(f"EPIC validation file not found: {path}")
    result = {}
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        required = {'video_id', 'start_timestamp', 'stop_timestamp'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"EPIC validation CSV missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            video_id = (row.get('video_id') or '').strip()
            if not valid_video_id(video_id):
                continue
            item = result.setdefault(video_id, {'video_id': video_id, 'action_count': 0, 'annotated_end_s': 0.0})
            item['action_count'] += 1
            try:
                end = parse_hhmmss(row['stop_timestamp'])
            except (ValueError, TypeError):
                continue
            item['annotated_end_s'] = max(item['annotated_end_s'], end)
    return result


def parse_hhmmss(raw: str) -> float:
    parts = raw.strip().split(':')
    if len(parts) != 3:
        raise ValueError(f"Not HH:MM:SS: {raw!r}")
    h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
    if h < 0 or m < 0 or m >= 60 or s < 0 or s >= 60:
        raise ValueError(f"Time out of range: {raw!r}")
    return h * 3600 + m * 60 + s


def select_epic_pilot(records: dict[str, dict], limit: int = 5) -> list[dict]:
    if not (1 <= limit <= 50):
        raise ValueError('Pilot size must be between 1 and 50')
    return [records[k] for k in sorted(records) if records[k]['action_count'] >= 1][:limit]


def find_epic_video(root: Path, video_id: str) -> Path | None:
    participant = video_id.split('_', 1)[0]
    choices = [
        root/'datasets'/'epic_kitchens'/'videos_download'/'EPIC-KITCHENS'/participant/'videos'/(video_id+'.MP4'),
        root/'datasets'/'epic_kitchens'/'videos_download'/'EPIC-KITCHENS'/participant/'videos'/(video_id+'.mp4'),
        root/'datasets'/'epic_kitchens'/'videos'/participant/(video_id+'.MP4'),
        root/'datasets'/'epic_kitchens'/'videos'/participant/(video_id+'.mp4'),
    ]
    for p in choices:
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None
