"""Restricted, static diagnostic for a legacy EPIC TSM checkpoint.

Never executes pickle object constructors. PyTorch calls use weights_only=True
exclusively. The static GLOBAL list is not an authenticity or safety guarantee.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pickletools
import re
import zipfile

MAX_PICKLE_BYTES = 32 * 1024 * 1024
MAX_MEMBERS = 10000


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def describe_archive(path: Path) -> dict:
    """Inspect ZIP headers and pickle opcode names without deserializing."""
    result = {'format': 'UNKNOWN', 'pickle_globals': [], 'pickle_bytes': None,
              'data_pickle_member': None, 'archive_member_count': 0}
    if not zipfile.is_zipfile(path):
        result['format'] = 'LEGACY_NON_ZIP_OR_INVALID'
        return result
    with zipfile.ZipFile(path, 'r') as archive:
        members = archive.infolist()
        result['archive_member_count'] = len(members)
        if len(members) > MAX_MEMBERS:
            result['format'] = 'TOO_MANY_MEMBERS'
            return result
        result['format'] = 'ZIP'
        picks = [m for m in members if m.filename == 'data.pkl' or m.filename.endswith('/data.pkl')]
        if len(picks) != 1:
            result['data_pickle_error'] = 'Expected one data.pkl; found ' + str(len(picks))
            return result
        item = picks[0]
        result['data_pickle_member'] = item.filename
        result['pickle_bytes'] = item.file_size
        if item.file_size > MAX_PICKLE_BYTES:
            result['data_pickle_error'] = 'data.pkl exceeds inspection size limit'
            return result
        data = archive.read(item)
    globals_seen = []
    try:
        for op, arg, _ in pickletools.genops(data):
            if op.name == 'GLOBAL':
                globals_seen.append(str(arg).replace(' ', '.', 1))
    except (ValueError, EOFError) as exc:
        result['data_pickle_error'] = 'Pickle opcode syntax error: ' + str(exc)[:160]
    result['pickle_globals'] = sorted(set(globals_seen))[:200]
    result['pickle_globals_truncated'] = len(set(globals_seen)) > 200
    return result


def classify_failure(message: str) -> str:
    message = message.lower()
    if 'unsupported global' in message or 'not an allowed global' in message or 'not allowlisted' in message:
        return 'RESTRICTED_UNPICKLER_UNSUPPORTED_GLOBAL'
    if 'can only build' in message or 'can only append' in message or 'weightsunpickler' in message:
        return 'RESTRICTED_UNPICKLER_OBJECT_TYPE'
    if 'non-tensor' in message:
        return 'STATE_DICT_NON_TENSOR'
    if 'state_dict' in message and ('lacks' in message or 'mapping' in message):
        return 'STATE_DICT_STRUCTURE'
    if 'file' in message and ('corrupt' in message or 'not found' in message):
        return 'CHECKPOINT_FILE_ERROR'
    return 'UNCLASSIFIED_COMPATIBILITY_FAILURE'


def inspect_checkpoint(path: Path, repo: Path | None = None) -> dict:
    result = {'release': '0.8.1', 'checkpoint': str(path), 'checkpoint_exists': path.is_file(),
              'restricted_loading_only': True, 'executed_checkpoint_objects': False,
              'inference_verified': False, 'status': 'NOT_RUN',
              'warning': 'Local checksum is not official authentication; an opcode scan is not a security proof.'}
    if not path.is_file():
        result['status'] = 'MISSING_CHECKPOINT'
        result['next_step'] = 'Recheck the protected weights/epic100/tsm_rgb.ckpt path.'
        return result
    result['checkpoint_bytes'] = path.stat().st_size
    result['checkpoint_sha256'] = digest(path)
    try:
        result['archive'] = describe_archive(path)
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        result['archive'] = {'format': 'UNREADABLE', 'error': str(exc)[:600]}
    if repo is not None:
        model_file = repo/'src/models/tsm.py'
        result['model_source_exists'] = model_file.is_file()
        if model_file.is_file():
            result['model_source_sha256'] = digest(model_file)
    try:
        import torch
        result['torch_version'] = torch.__version__
        unsafe_reader = getattr(torch.serialization, 'get_unsafe_globals_in_checkpoint', None)
        if unsafe_reader is not None:
            try:
                result['unsafe_globals_static'] = sorted(unsafe_reader(str(path)))[:150]
            except Exception as exc:
                result['unsafe_globals_static_error'] = (type(exc).__name__ + ': ' + str(exc))[:900]
        try:
            artifact = torch.load(str(path), map_location='cpu', weights_only=True)
            if not isinstance(artifact, dict):
                raise TypeError('Top-level object is not a dict')
            state = artifact.get('state_dict', artifact)
            if not isinstance(state, dict) or not state:
                raise TypeError('No nonempty state_dict mapping')
            if not all(isinstance(key, str) and isinstance(tensor, torch.Tensor) for key,tensor in state.items()):
                raise TypeError('state_dict contains non-tensor items')
            result['status'] = 'RESTRICTED_STATE_DICT_READABLE'
            result['state_tensor_count'] = len(state)
            result['candidate_classifier_heads'] = [
                {'name': k, 'shape': list(v.shape)}
                for k,v in state.items()
                if v.ndim == 2 and v.shape[0] in (97, 300, 397)
            ][:30]
            result['next_step'] = 'Attempt the existing RUN_36 adapter; exact architecture matching is still required.'
        except Exception as exc:
            message = str(exc)
            result['status'] = 'RESTRICTED_CHECKPOINT_LOAD_BLOCKED'
            result['error_type'] = type(exc).__name__
            result['blocker_detail'] = message[:5000]
            result['failure_kind'] = classify_failure(message)
            result['next_step'] = ('Share this report so the exact legacy checkpoint metadata can be addressed; '
                                   'do not enable weights_only=False or blindly allowlist classes.')
    except ImportError as exc:
        result['status'] = 'PYTORCH_NOT_INSTALLED'
        result['blocker_detail'] = str(exc)
        result['next_step'] = 'Run from the ActionLens project venv already used by RUN_35.'
    return result


def save_report(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.tmp')
    pending.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    pending.replace(path)
