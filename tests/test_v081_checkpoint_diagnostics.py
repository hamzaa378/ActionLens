import importlib.util
import tempfile
import unittest
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.tsm_checkpoint_diagnostics_v081 import (
    describe_archive, inspect_checkpoint, classify_failure, save_report,
)

class UnsafeMetadata:
    pass


class CheckpointDiagnosticsTests(unittest.TestCase):
    def test_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            report=inspect_checkpoint(Path(tmp)/'missing.ckpt')
            self.assertEqual(report['status'],'MISSING_CHECKPOINT')
    def test_non_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'legacy.ckpt';path.write_bytes(b'plain')
            self.assertEqual(describe_archive(path)['format'],'LEGACY_NON_ZIP_OR_INVALID')
    def test_disassemble_pickle_static(self):
        import pickle
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fake.ckpt'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('checkpoint/data.pkl',pickle.dumps({'a':1},protocol=2))
            result=describe_archive(path)
            self.assertEqual(result['format'],'ZIP')
            self.assertEqual(result['data_pickle_member'],'checkpoint/data.pkl')
    def test_failure_classification(self):
        self.assertEqual(classify_failure('Unsupported global: GLOBAL x.y'),'RESTRICTED_UNPICKLER_UNSUPPORTED_GLOBAL')
        self.assertEqual(classify_failure('Checkpoint contains non-tensor state items'),'STATE_DICT_NON_TENSOR')
    def test_report_saves(self):
        with tempfile.TemporaryDirectory() as tmp:
            import json
            path=Path(tmp)/'sub/report.json';save_report(path,{'k':2})
            self.assertEqual(json.loads(path.read_text())['k'],2)
    @unittest.skipUnless(importlib.util.find_spec('torch'),'requires torch')
    def test_weights_only_tensor_checkpoint_passes(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'safe.ckpt'
            torch.save({'state_dict':{'model.new_fc.weight':torch.zeros(397,2048)}},path)
            result=inspect_checkpoint(path)
            self.assertEqual(result['status'],'RESTRICTED_STATE_DICT_READABLE')
            self.assertEqual(result['state_tensor_count'],1)
            self.assertTrue(result['candidate_classifier_heads'])
    @unittest.skipUnless(importlib.util.find_spec('torch'),'requires torch')
    def test_weights_only_unsafe_global_fails_closed(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'unsafe.ckpt'
            torch.save({'state_dict':{'m':torch.zeros(1)},'unsafe_metadata':UnsafeMetadata()},path)
            result=inspect_checkpoint(path)
            self.assertEqual(result['status'],'RESTRICTED_CHECKPOINT_LOAD_BLOCKED')
            self.assertIn('Unsupported global',result['blocker_detail'])
            self.assertFalse(result['inference_verified'])
            self.assertTrue(result['restricted_loading_only'])

if __name__=='__main__':unittest.main()
