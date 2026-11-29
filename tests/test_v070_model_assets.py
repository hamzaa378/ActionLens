from __future__ import annotations
import csv,json,os,tempfile,unittest,zipfile
from pathlib import Path
from actionlens.epic_tsm_security_v070 import inspect_checkpoint_archive,model_asset_gate

class AssetTests(unittest.TestCase):
    def test_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            x=inspect_checkpoint_archive(Path(d)/'missing.ckpt')
            self.assertEqual(x['status'],'NOT_DOWNLOADED')
    def test_reject_html(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tsm_rgb.ckpt';p.write_bytes(b'<html>' + b'x'*1024*1024)
            self.assertEqual(inspect_checkpoint_archive(p)['status'],'REJECTED_UNRECOGNIZED_FORMAT')
    def test_corrupt_zip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tsm_rgb.ckpt';p.write_bytes(b'PK\x03\x04' + b'a'*1024*1024)
            self.assertEqual(inspect_checkpoint_archive(p)['status'],'REJECTED_CORRUPT_ARCHIVE')
    def test_pytorch_zip_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tsm_rgb.ckpt'
            with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_STORED) as z:
                z.writestr('archive/data.pkl',b'fixture no python pickle invoked')
                z.writestr('archive/data/0',os.urandom(1024*1024+50))
            info=inspect_checkpoint_archive(p)
            self.assertEqual(info['status'],'ARCHIVE_PLAUSIBLE_NOT_AUTHENTICATED')
            self.assertFalse(info['authenticity_verified'])
            self.assertFalse(info['load_attempted'])
    def test_unsafe_zip_member_path(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tsm_rgb.ckpt'
            with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_STORED) as z:
                z.writestr('../archive/data.pkl',b'x')
                z.writestr('archive/data/0',os.urandom(1024*1024+10))
            self.assertEqual(inspect_checkpoint_archive(p)['status'],'REJECTED_CORRUPT_ARCHIVE')
    def test_legacy_pickle_not_deserialized(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tsm_rgb.ckpt';p.write_bytes(b'\x80\x04'+b'B'*1024*1024)
            self.assertEqual(inspect_checkpoint_archive(p)['status'],'LEGACY_PICKLE_NOT_DESERIALIZED')
    def test_asset_gate_empty(self):
        with tempfile.TemporaryDirectory() as d:
            info=model_asset_gate(Path(d))
            self.assertFalse(info['safe_to_attempt_automatic_inference'])
            self.assertFalse(info['official_repo_present'])
            self.assertEqual(info['status'],'NEEDS_MODEL_ASSETS_OR_COMPATIBILITY')

if __name__=='__main__':unittest.main()
