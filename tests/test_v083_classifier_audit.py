"""v0.8.3 regression: strict model can succeed with nested classifier registration."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from actionlens.epic_tsm_v080 import TSMCompatibilityError
from actionlens.epic_tsm_v083_gate import audit_classifier_state

spec = importlib.util.spec_from_file_location('verify_tsm_strict_v083', ROOT/'scripts/verify_tsm_strict_v083.py')
v083 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v083)

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


@unittest.skipIf(torch is None, 'Torch is optional in source-only environment')
class ClassifierAuditTests(unittest.TestCase):
    def model(self, nested=False):
        m=nn.Module()
        if nested:
            m.model=nn.Module()
            m.model.new_fc=nn.Linear(2048,397)
        else:
            m.new_fc=nn.Linear(2048,397)
        return m

    def source(self, model, prefix='model.'):
        return {prefix+k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

    def test_direct_classifier_registered_state(self):
        model=self.model()
        result=audit_classifier_state(model,self.source(model),'model.')
        self.assertEqual(result['registered_weight_key'],'new_fc.weight')
        self.assertTrue(result['weight_values_identical_to_checkpoint'])

    def test_nested_classifier_registered_state(self):
        model=self.model(nested=True)
        self.assertFalse(hasattr(model,'new_fc'))  # v0.8.2 incorrectly blocked this
        result=audit_classifier_state(model,self.source(model),'model.')
        self.assertEqual(result['registered_weight_key'],'model.new_fc.weight')
        self.assertTrue(result['bias_values_identical_to_checkpoint'])

    def test_no_prefix_nested_classifier(self):
        model=self.model(nested=True)
        result=audit_classifier_state(model,self.source(model,''),'')
        self.assertEqual(result['checkpoint_weight_key'],'model.new_fc.weight')

    def test_missing_bias(self):
        model=self.model()
        source=self.source(model)
        source.pop('model.new_fc.bias')
        with self.assertRaisesRegex(TSMCompatibilityError,'missing classifier tensor'):
            audit_classifier_state(model,source,'model.')

    def test_wrong_checkpoint_tensor(self):
        model=self.model()
        source=self.source(model)
        source['model.new_fc.weight'][0,0]+=1
        with self.assertRaisesRegex(TSMCompatibilityError,'values differ'):
            audit_classifier_state(model,source,'model.')

    def test_wrong_checkpoint_dtype(self):
        model=self.model()
        source=self.source(model)
        source['model.new_fc.bias']=source['model.new_fc.bias'].to(torch.float64)
        with self.assertRaisesRegex(TSMCompatibilityError,'dtype mismatch'):
            audit_classifier_state(model,source,'model.')

    def test_wrong_shape(self):
        m=nn.Module();m.new_fc=nn.Linear(2048,396)
        with self.assertRaisesRegex(TSMCompatibilityError,'shape mismatch'):
            audit_classifier_state(m,self.source(m),'model.')

    def test_no_classifier_registered(self):
        m=nn.Module();m.other=nn.Linear(2048,397)
        with self.assertRaisesRegex(TSMCompatibilityError,'registered new_fc.weight'):
            audit_classifier_state(m,self.source(m),'model.')

    def test_ambiguous_classifier(self):
        m=nn.Module();m.first=nn.Module();m.second=nn.Module()
        m.first.new_fc=nn.Linear(2048,397)
        m.second.new_fc=nn.Linear(2048,397)
        with self.assertRaisesRegex(TSMCompatibilityError,'found 2'):
            audit_classifier_state(m,self.source(m),'model.')

    def test_not_tensor(self):
        m=self.model();source=self.source(m)
        source['model.new_fc.weight']='not a tensor'
        with self.assertRaisesRegex(TSMCompatibilityError,'not a PyTorch tensor'):
            audit_classifier_state(m,source,'model.')

    def test_invalid_prefix(self):
        m=self.model()
        with self.assertRaisesRegex(TSMCompatibilityError,'Invalid prefix'):
            audit_classifier_state(m,self.source(m),None)

    def test_verify_gate_real_strict_load_nested(self):
        # A mock research model that *really* loads all weights with strict=True
        # and has a nested new_fc to reproduce the false negative in v0.8.2.
        m=self.model(nested=True)
        state=self.source(m,'module.')
        with tempfile.TemporaryDirectory() as d:
            report=Path(d)/'gate.json'
            ckpt=Path(d)/'mock.ckpt';ckpt.write_bytes(b'not an actual research checkpoint')
            def exact_load(repo, original_state, device='cpu'):
                new=self.model(nested=True)
                mapped={k.removeprefix('module.'):t for k,t in original_state.items()}
                new.load_state_dict(mapped,strict=True)
                return new,'module.'
            with patch.object(v083,'model_origin',return_value={'commit':v083.SOURCE_COMMIT}), \
                 patch.object(v083,'sha256_file',return_value=v083.CHECKPOINT_SHA256), \
                 patch.object(v083,'safe_checkpoint',return_value=state), \
                 patch.object(v083,'load_official_tsm',side_effect=exact_load):
                outcome=v083.verify(ckpt,Path(d),report=report)
            self.assertEqual(outcome['status'],'STRICT_MODEL_STATE_MATCHED')
            self.assertEqual(outcome['classifier_audit']['registered_weight_key'],'model.new_fc.weight')
            self.assertFalse(outcome['real_video_inference'])
            self.assertTrue(report.exists())

    def test_gate_rejects_unpinned_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            report=Path(d)/'gate.json'
            with patch.object(v083,'model_origin',return_value={'commit':v083.SOURCE_COMMIT}), \
                 patch.object(v083,'sha256_file',return_value='0'*64), \
                 patch.object(v083,'safe_checkpoint') as reader:
                outcome=v083.verify(Path(d)/'ckpt',Path(d),report=report)
            self.assertEqual(outcome['status'],'STRICT_MODEL_COMPATIBILITY_BLOCKED')
            reader.assert_not_called()

    def test_gate_rejects_unpinned_source(self):
        with tempfile.TemporaryDirectory() as d:
            report=Path(d)/'gate.json'
            with patch.object(v083,'model_origin',return_value={'commit':'0'*40}), \
                 patch.object(v083,'sha256_file') as digester:
                outcome=v083.verify(Path(d)/'ckpt',Path(d),report=report)
            self.assertEqual(outcome['status'],'STRICT_MODEL_COMPATIBILITY_BLOCKED')
            digester.assert_not_called()

    def test_gate_cpu_only(self):
        with tempfile.TemporaryDirectory() as d:
            report=Path(d)/'gate.json'
            with patch.object(v083,'model_origin') as orig:
                outcome=v083.verify(Path(d)/'ckpt',Path(d),device='cuda',report=report)
            self.assertEqual(outcome['status'],'STRICT_MODEL_COMPATIBILITY_BLOCKED')
            orig.assert_not_called()


if __name__=='__main__':unittest.main()
