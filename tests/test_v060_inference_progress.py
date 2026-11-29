import json
import sys
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens.inference_progress import source_identity,load_progress,save_progress,ProgressMismatchError

class TestInferenceProgress(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.video=self.root/'example.MP4';self.video.write_bytes(b'video test payload')
        self.windows=[(0.,4.),(2.,6.)]
        self.identity=source_identity(self.video,duration=6.,model_sha256='a'*64,window=4.,stride=2.,expected_windows=2)
        self.journal=self.root/'state.partial.json'
        self.row={'window_index':0,'start':0.,'end':4.,'top1_label':'cooking','top1_confidence':.5,
                  'top5':[{'class_id':0,'label':'cooking','confidence':.5}]}
    def tearDown(self):self.tmp.cleanup()
    def test_no_prior(self):self.assertEqual(load_progress(self.journal,identity=self.identity,windows=self.windows),[])
    def test_save_and_load(self):
        save_progress(self.journal,identity=self.identity,predictions=[self.row])
        self.assertEqual(load_progress(self.journal,identity=self.identity,windows=self.windows),[self.row])
    def test_checkpoint_hash_changed(self):
        save_progress(self.journal,identity=self.identity,predictions=[self.row]);changed=dict(self.identity);changed['checkpoint_sha256']='f'*64
        with self.assertRaises(ProgressMismatchError):load_progress(self.journal,identity=changed,windows=self.windows)
    def test_video_mtime_changed(self):
        save_progress(self.journal,identity=self.identity,predictions=[self.row]);self.video.write_bytes(b'edited')
        changed=source_identity(self.video,duration=6.,model_sha256='a'*64,window=4.,stride=2.,expected_windows=2)
        with self.assertRaises(ProgressMismatchError):load_progress(self.journal,identity=changed,windows=self.windows)
    def test_bad_index(self):
        save_progress(self.journal,identity=self.identity,predictions=[{**self.row,'window_index':12}])
        with self.assertRaises(ProgressMismatchError):load_progress(self.journal,identity=self.identity,windows=self.windows)
    def test_bad_timestamp(self):
        save_progress(self.journal,identity=self.identity,predictions=[{**self.row,'end':5.}])
        with self.assertRaises(ProgressMismatchError):load_progress(self.journal,identity=self.identity,windows=self.windows)
    def test_bad_confidence(self):
        save_progress(self.journal,identity=self.identity,predictions=[{**self.row,'top1_confidence':2.}])
        with self.assertRaises(ProgressMismatchError):load_progress(self.journal,identity=self.identity,windows=self.windows)
    def test_invalid_sha(self):
        with self.assertRaises(ValueError):source_identity(self.video,duration=6.,model_sha256='x',window=4.,stride=2.,expected_windows=2)

if __name__=='__main__':unittest.main()
