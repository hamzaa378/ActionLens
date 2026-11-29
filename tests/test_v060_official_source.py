import sys,unittest,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_epic_official_v060 import inspect_checkpoint,hash_file

class TestOfficialSource(unittest.TestCase):
    def test_missing(self):
        with tempfile.TemporaryDirectory() as d:
            result=inspect_checkpoint(Path(d)/'missing.ckpt')
            self.assertFalse(result['present'])
    def test_html_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fake.ckpt';p.write_bytes(b'<html>'*300000)
            result=inspect_checkpoint(p)
            self.assertFalse(result['plausible_checkpoint'])
    def test_tiny_fake_zip_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fake.ckpt';p.write_bytes(b'PK\x03\x04'+b'a'*100)
            self.assertFalse(inspect_checkpoint(p)['plausible_checkpoint'])
    def test_sha256(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.bin';p.write_bytes(b'hello')
            self.assertEqual(hash_file(p),hashlib.sha256(b'hello').hexdigest())

if __name__=='__main__':unittest.main()
