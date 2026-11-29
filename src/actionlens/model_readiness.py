"""Non-download, non-executing model compatibility preflight.

Checkpoint weights are not fetched, loaded or assumed to be EPIC compatible.
Separate an installed framework from an evaluated model.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import platform
from typing import Any


def inspect_runtime(checkpoint: Path | None = None) -> dict[str, Any]:
    deps={name:importlib.util.find_spec(name) is not None for name in ('torch','torchvision','transformers','timm','numpy','PIL')}
    ck_path=checkpoint.resolve() if checkpoint else None
    ck_found=bool(ck_path and ck_path.is_file())
    notes=[]
    if not deps['torch']:notes.append('PyTorch not installed in this environment; no GPU inference available')
    if not ck_found:notes.append('No local pretrained EPIC action checkpoint supplied')
    notes.append('Generic Kinetics model labels are NOT automatically equivalent to EPIC verb/noun classes')
    return {'release':'0.4.0','stage':'MODEL_READINESS_ONLY_NO_INFERENCE',
            'python_version':platform.python_version(),'dependencies':deps,
            'checkpoint_path':str(ck_path) if ck_path else None,'checkpoint_present':ck_found,
            'ready_for_model_inference':False,
            'notes':notes,'required_for_epic_action_recognition':['EPIC-compatible 97-verb/300-noun heads',
              'verified checkpoint weights and preprocessing','tested inference adapter','measured held-out predictions']}
