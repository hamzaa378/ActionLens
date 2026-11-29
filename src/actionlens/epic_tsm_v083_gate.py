"""ActionLens v0.8.3: exact post-load TSM head integrity check.

The official TSM classifier can be registered beneath a wrapper. Testing the
public ``new_fc`` attribute a second time is redundant and can reject an
otherwise strictly loaded model. Check the actual registered state keys and
identical checkpoint tensor values instead. The model must FIRST have passed
a complete ``load_state_dict(strict=True)`` in load_official_tsm.
"""
from __future__ import annotations

from typing import Any, Mapping

from .epic_tsm_v080 import TSMCompatibilityError, CLASSES


HEAD_IN_FEATURES = 2048


def audit_classifier_state(model: Any, checkpoint_state: Mapping[str, Any], prefix: str) -> dict:
    """Verify correct classifier tensors are loaded, not inferred from attributes.

    This function must only be called after load_official_tsm's strict state
    load has returned. The checkpoint is never modified. Both classifier
    tensors must equal the source tensors element for element.
    """
    import torch

    if not isinstance(prefix, str):
        raise TSMCompatibilityError('Invalid prefix returned from strict state loader')
    model_state = model.state_dict()
    if not isinstance(model_state, Mapping) or not model_state:
        raise TSMCompatibilityError('Loaded model has no registered state')
    candidates = [key for key in model_state
                  if key == 'new_fc.weight' or key.endswith('.new_fc.weight')]
    if len(candidates) != 1:
        raise TSMCompatibilityError(
            f'Expected one registered new_fc.weight, found {len(candidates)}: {candidates[:4]}')
    key = candidates[0]
    bias_key = key[:-len('weight')] + 'bias'
    if bias_key not in model_state:
        raise TSMCompatibilityError('Classifier bias missing from loaded state')

    expected_shapes = {key: (CLASSES, HEAD_IN_FEATURES), bias_key: (CLASSES,)}
    for model_key, shape in expected_shapes.items():
        checkpoint_key = prefix + model_key
        if checkpoint_key not in checkpoint_state:
            raise TSMCompatibilityError(f'Original checkpoint missing classifier tensor: {checkpoint_key}')
        loaded = model_state[model_key]
        source = checkpoint_state[checkpoint_key]
        if not isinstance(loaded, torch.Tensor) or not isinstance(source, torch.Tensor):
            raise TSMCompatibilityError(f'Classifier tensor is not a PyTorch tensor: {model_key}')
        if tuple(loaded.shape) != shape or tuple(source.shape) != shape:
            raise TSMCompatibilityError(
                f'Classifier shape mismatch for {model_key}: loaded {tuple(loaded.shape)}, '
                f'checkpoint {tuple(source.shape)}, expected {shape}')
        if loaded.dtype != source.dtype:
            raise TSMCompatibilityError(f'Classifier dtype mismatch: {model_key}')
        if not torch.equal(loaded.detach().cpu(), source.detach().cpu()):
            raise TSMCompatibilityError(f'Classifier values differ after strict load: {model_key}')
    return {
        'registered_weight_key': key,
        'registered_bias_key': bias_key,
        'checkpoint_weight_key': prefix + key,
        'classifier_weight_shape': [CLASSES, HEAD_IN_FEATURES],
        'classifier_bias_shape': [CLASSES],
        'weight_values_identical_to_checkpoint': True,
        'bias_values_identical_to_checkpoint': True,
        'strict_state_load_preceded_this_audit': True,
    }
