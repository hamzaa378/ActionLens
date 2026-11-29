"""v0.8.4 regression: official TSM overrides train() without returning self.

The *real* project loader must not turn a strictly loaded network into None
when switching it to eval mode. This tests the loader, not a stand-in caller.
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from actionlens.epic_tsm_v080 import load_official_tsm, TSMCompatibilityError
from actionlens.epic_tsm_v083_gate import audit_classifier_state

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


@unittest.skipIf(torch is None, 'Torch optional in source-only environment')
class OriginalTSMTrainOverrideTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        (self.repo / 'src/models').mkdir(parents=True)
        (self.repo / 'src/ops').mkdir(parents=True)
        (self.repo / 'src/models/tsm.py').write_text('# test fixture model stub\n')
        (self.repo / 'src/ops/temporal_shift.py').write_text('# test fixture model stub\n')

    def _run(self, legacy_override=True):
        class MockOfficialTSM(nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                assert kwargs['num_class'] == 397
                assert kwargs['pretrained'] is None
                self.new_fc = nn.Linear(2048, 397)
            if legacy_override:
                # Mirrors the actual pinned official implementation: no return.
                def train(self, mode=True):
                    super().train(mode)
        fixture = MockOfficialTSM(num_class=397, pretrained=None)
        state = {'model.'+k: v.clone() for k, v in fixture.state_dict().items()}
        models = types.ModuleType('models'); models.__path__ = []
        models_tsm = types.ModuleType('models.tsm'); models_tsm.TSM = MockOfficialTSM
        with patch.dict(sys.modules, {'models': models, 'models.tsm': models_tsm}):
            result, prefix = load_official_tsm(self.repo, state, device='cpu')
        return result, prefix, state

    def test_official_train_override_makes_eval_return_none(self):
        class BrokenReturn(nn.Module):
            def train(self, mode=True):
                super().train(mode)
        obj = BrokenReturn()
        self.assertIsNone(obj.eval())
        self.assertFalse(obj.training)

    def test_real_loader_preserves_model_with_legacy_train_override(self):
        model, prefix, state = self._run(legacy_override=True)
        self.assertIsInstance(model, nn.Module)
        self.assertFalse(model.training)
        self.assertEqual(prefix, 'model.')
        self.assertEqual(len(model.state_dict()), len(state))
        audit = audit_classifier_state(model, state, prefix)
        self.assertTrue(audit['weight_values_identical_to_checkpoint'])

    def test_real_loader_accepts_normal_module_behavior(self):
        model, prefix, state = self._run(legacy_override=False)
        self.assertIsInstance(model, nn.Module)
        self.assertFalse(model.training)
        audit = audit_classifier_state(model, state, prefix)
        self.assertEqual(audit['classifier_weight_shape'], [397, 2048])

    def test_v084_gate_uses_real_loader_and_reports_eval_mode(self):
        import importlib.util
        import tempfile
        spec = importlib.util.spec_from_file_location(
            'v084_gate', ROOT / 'scripts/verify_tsm_strict_v084.py')
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)

        class MockOfficialTSM(nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.new_fc = nn.Linear(2048, 397)
            def train(self, mode=True):
                super().train(mode)  # intentionally returns None
        original = MockOfficialTSM()
        state = {'model.' + k: v.clone() for k, v in original.state_dict().items()}
        models = types.ModuleType('models'); models.__path__ = []
        models_tsm = types.ModuleType('models.tsm'); models_tsm.TSM = MockOfficialTSM
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / 'status.json'
            with patch.dict(sys.modules, {'models': models, 'models.tsm': models_tsm}), \
                 patch.object(gate, 'model_origin', return_value={'commit': gate.SOURCE_COMMIT}), \
                 patch.object(gate, 'sha256_file', return_value=gate.CHECKPOINT_SHA256), \
                 patch.object(gate, 'safe_checkpoint', return_value=state):
                outcome = gate.verify(Path(d) / 'mock.ckpt', self.repo, report=report)
            self.assertEqual(outcome['status'], 'STRICT_MODEL_STATE_MATCHED')
            self.assertEqual(outcome['model_class'], 'MockOfficialTSM')
            self.assertTrue(outcome['eval_mode'])
            self.assertTrue(outcome['classifier_audit']['weight_values_identical_to_checkpoint'])
            self.assertFalse(outcome['real_video_inference'])
            self.assertTrue(report.exists())

    def test_real_loader_rejects_missing_weight_without_partial_fallback(self):
        class MockOfficialTSM(nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.new_fc = nn.Linear(2048, 397)
            def train(self, mode=True):
                super().train(mode)
        fixture = MockOfficialTSM(num_class=397, pretrained=None)
        state = {'model.'+k: v.clone() for k, v in fixture.state_dict().items()}
        state.pop('model.new_fc.bias')
        models = types.ModuleType('models'); models.__path__ = []
        models_tsm = types.ModuleType('models.tsm'); models_tsm.TSM = MockOfficialTSM
        with patch.dict(sys.modules, {'models': models, 'models.tsm': models_tsm}):
            with self.assertRaisesRegex(TSMCompatibilityError, 'No exact prefix-only'):
                load_official_tsm(self.repo, state, device='cpu')


if __name__ == '__main__':
    unittest.main()
