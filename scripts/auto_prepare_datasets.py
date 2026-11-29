"""Run the entire metadata acquisition pipeline in one resumable invocation.

Standard library only. Never downloads original videos or executes upstream crawler
scripts. Each task has an independent exit code and a captured local log.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = [
    ('clone_metadata', 'scripts/acquire_metadata.py'),
    ('epic_pilot_manifest', 'scripts/build_epic_manifest.py'),
    ('fpvsum_inventory', 'scripts/inventory_fpvsum.py'),
    ('dataset_audit', 'scripts/audit_datasets.py'),
]


def run_pipeline(root: Path = ROOT, python_exe: str = sys.executable) -> int:
    root = root.resolve()
    reports = root / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    state = root / '_state'
    state.mkdir(parents=True, exist_ok=True)
    result = {
        'release': '0.3.0', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'metadata_and_manifests_only', 'original_media_downloaded': False,
        'python_executable': str(python_exe), 'steps': [],
    }
    failed = False
    for name, rel in PIPELINE:
        script = root / rel
        start = time.monotonic()
        print(f'\n==== {name.upper()} ====', flush=True)
        logpath = reports / f'dataset_setup_{name}.log'
        try:
            with logpath.open('w', encoding='utf-8') as log:
                with subprocess.Popen(
                    [str(python_exe), '-u', str(script)], cwd=str(root),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace',
                ) as process:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                    code = process.wait()
        except OSError as error:
            code = 2
            logpath.write_text(f'{type(error).__name__}: {error}\n', encoding='utf-8')
            print('ERROR:', error, flush=True)
        duration = round(time.monotonic() - start, 3)
        print(f'STEP_RESULT: {name} exit={code} seconds={duration} log={logpath}', flush=True)
        result['steps'].append({'name': name, 'exit_code': code, 'duration_seconds': duration,
                                'log': str(logpath)})
        if code:
            failed = True
    result['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    result['status'] = 'INCOMPLETE' if failed else 'METADATA_READY'
    reportpath = state / 'dataset_setup_latest.json'
    reportpath.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'\nAUTO_DATASET_SETUP: {result["status"]}')
    print(f'STATUS_REPORT: {reportpath}')
    print('VIDEOS: NOT REQUESTED; run the separate opt-in media command if needed.')
    return 2 if failed else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    a = parser.parse_args()
    sys.exit(run_pipeline(a.root))
