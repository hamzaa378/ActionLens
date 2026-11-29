import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_tsm_v080 import summarize_state,exact_prefix_mapping,TSMCompatibilityError,survey_checkpoint
spec=importlib.util.spec_from_file_location('verify_tsm_strict_v082',ROOT/'scripts/verify_tsm_strict_v082.py')
verify_script=importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_script)

class FakeTensor:
    def __init__(self,shape):self.shape=shape

class SurveyTests(unittest.TestCase):
    def test_batchnorm_scalar_is_accepted(self):
        values={'model.base_model.bn1.num_batches_tracked':FakeTensor(()),
                'model.new_fc.weight':FakeTensor((397,2048))}
        result=summarize_state(values)
        self.assertEqual(result['scalar_tensor_count'],1)
        self.assertEqual(result['tensor_count'],2)
        self.assertEqual(result['candidate_classifier_heads'][0]['shape'],[397,2048])
    def test_scalar_mapping_preserved_without_mutation(self):
        scalar=FakeTensor(())
        old={'model.base_model.bn1.num_batches_tracked':scalar}
        expected={'base_model.bn1.num_batches_tracked':FakeTensor(())}
        prefix,mapped=exact_prefix_mapping(old,expected)
        self.assertEqual(prefix,'model.')
        self.assertIs(mapped['base_model.bn1.num_batches_tracked'],scalar)
    def test_nonpositive_dim_rejected(self):
        with self.assertRaises(TSMCompatibilityError):summarize_state({'x':FakeTensor((0,32))})
    def test_high_rank_rejected(self):
        with self.assertRaises(TSMCompatibilityError):summarize_state({'x':FakeTensor((1,)*7)})
    def test_invalid_key_rejected(self):
        with self.assertRaises(TSMCompatibilityError):summarize_state({'':FakeTensor(())})

@unittest.skipUnless(importlib.util.find_spec('torch'),'Torch optional in source-only install')
class RestrictedCheckpointTests(unittest.TestCase):
    def test_survey_real_scalar_tensor_weights_only(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'fake.ckpt'
            torch.save({'state_dict':{'model.base_model.bn1.num_batches_tracked':torch.tensor(12,dtype=torch.long),
                                      'model.new_fc.weight':torch.ones((397,2048))}},path)
            report=survey_checkpoint(path,Path(td)/'survey.json')
            self.assertEqual(report['status'],'SAFE_TENSORS_INSPECTED_NOT_MODEL_INFERENCE')
            self.assertEqual(report['tensor_survey']['scalar_tensor_count'],1)
            self.assertEqual(json.loads((Path(td)/'survey.json').read_text())['tensor_survey']['tensor_count'],2)
    def test_reject_missing_model_repo_before_load(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'report.json'
            out=verify_script.verify(Path(td)/'nonexistent.ckpt',Path(td)/'absent-repo',report=path)
            self.assertEqual(out['status'],'STRICT_MODEL_COMPATIBILITY_BLOCKED')
            self.assertFalse(out['real_video_inference'])
            self.assertTrue(path.is_file())
    def test_strict_model_gate_uses_no_unsafe_fallback(self):
        class Head:
            weight=FakeTensor((397,2048))
        class Model:
            new_fc=Head()
            def state_dict(self):return {'new_fc.weight':FakeTensor((397,2048))}
        with tempfile.TemporaryDirectory() as td:
            ckpt=Path(td)/'fake.ckpt';ckpt.write_bytes(b'fake')
            statusfile=Path(td)/'report.json'
            with patch.object(verify_script,'model_origin',return_value={'commit':'a'*40}), \
                 patch.object(verify_script,'sha256_file',return_value='b'*64), \
                 patch.object(verify_script,'safe_checkpoint',return_value={'model.new_fc.weight':FakeTensor((397,2048))}), \
                 patch.object(verify_script,'load_official_tsm',return_value=(Model(),'model.')) as loader:
                out=verify_script.verify(ckpt,Path(td),report=statusfile)
            self.assertEqual(out['status'],'STRICT_MODEL_STATE_MATCHED')
            self.assertEqual(out['prefix_removed'],'model.')
            self.assertFalse(out['real_video_inference'])
            self.assertEqual(loader.call_args.kwargs['device'],'cpu')
