"""v0.5 no-network tests: actual decoder + data contract; ML checkpoint remains opt-in."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens.pretrained_video import (MODEL_ID,MODEL_URL,WIDTH,HEIGHT,CLIP_FRAMES,
    ModelReadinessError,bounded_windows,checkpoint_location,checkpoint_status,
    ffmpeg_decode_clip,merge_generic_segments,model_filename)

class TestV050Windowing(unittest.TestCase):
    def test_default_count_short_video(self):
        self.assertEqual(bounded_windows(6,max_windows=0),[(0.,4.),(2.,6.),(4.,6.)])
    def test_default_limit(self):
        self.assertEqual(len(bounded_windows(561.536)),8)
    def test_full_p01(self):
        all_windows=bounded_windows(561.536,max_windows=0)
        self.assertEqual(len(all_windows),281)
        self.assertEqual(all_windows[-1],(560.,561.536))
    def test_reject_long_video(self):
        with self.assertRaises(ValueError):bounded_windows(4000)
    def test_nan(self):
        with self.assertRaises(ValueError):bounded_windows(float('nan'))
    def test_zero_stride(self):
        with self.assertRaises(ValueError):bounded_windows(5,stride=0)
    def test_bad_window_counts(self):
        with self.assertRaises(ValueError):bounded_windows(5,max_windows=-1)
    def test_tiny_tail_excluded(self):
        self.assertEqual(bounded_windows(4.1,max_windows=0),[(0.,4.),(2.,4.1)])
    def test_third_party_url_rejected(self):
        with self.assertRaises(ValueError):model_filename('https://untrusted.invalid/foo.pth')
    def test_official_name(self):
        self.assertEqual(model_filename(),'r3d_18-b3b3357e.pth')

class TestV050Checkpoint(unittest.TestCase):
    def test_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=checkpoint_status(Path(tmp))
            self.assertFalse(d['present']);self.assertIsNone(d['checksum_prefix_pass'])
    def test_wrong_hash_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=checkpoint_location(root);p.parent.mkdir(parents=True)
            p.write_bytes(b'NOT A MODEL')
            d=checkpoint_status(root,sha256_full=True)
            self.assertTrue(d['present']);self.assertFalse(d['checksum_prefix_pass'])
            self.assertEqual(d['sha256'],hashlib.sha256(b'NOT A MODEL').hexdigest())

class TestV050Segments(unittest.TestCase):
    def test_merges_same_label(self):
        rows=[{'start':0,'end':4,'top1_label':'cooking','top1_confidence':0.4},
              {'start':2,'end':6,'top1_label':'cooking','top1_confidence':0.8},
              {'start':4,'end':8,'top1_label':'cleaning','top1_confidence':0.5}]
        out=merge_generic_segments(rows)
        self.assertEqual(len(out),2)
        self.assertEqual(out[0]['end'],6)
        self.assertEqual(out[0]['confidence_peak'],0.8)
        self.assertEqual(out[0]['windows'],2)
    def test_filters_confidence(self):
        self.assertEqual(merge_generic_segments([{'start':0,'end':4,'top1_label':'a','top1_confidence':.2}],min_confidence=.3),[])
    def test_bad_threshold(self):
        with self.assertRaises(ValueError):merge_generic_segments([],min_confidence=1.2)
    def test_invalid_model_score(self):
        with self.assertRaises(ValueError):merge_generic_segments([{'start':0,'end':2,'top1_label':'x','top1_confidence':1.4}])

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'Requires ffmpeg/ffprobe')
class TestV050RealFFmpeg(unittest.TestCase):
    def test_exact_frames_16(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp4=Path(tmp)/'tiny.mp4'
            subprocess.run([shutil.which('ffmpeg'),'-hide_banner','-loglevel','error','-f','lavfi',
                '-i','testsrc2=size=320x180:rate=12','-t','2','-c:v','mpeg4','-y',str(mp4)],
                check=True,timeout=25)
            raw=ffmpeg_decode_clip(mp4,0,1.5)
            self.assertEqual(len(raw),CLIP_FRAMES*WIDTH*HEIGHT*3)
            self.assertTrue(any(raw))
    def test_tail_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp4=Path(tmp)/'tiny.mp4'
            subprocess.run([shutil.which('ffmpeg'),'-hide_banner','-loglevel','error','-f','lavfi',
                '-i','testsrc2=size=320x180:rate=12','-t','1','-c:v','mpeg4','-y',str(mp4)],
                check=True,timeout=25)
            raw=ffmpeg_decode_clip(mp4,0,.99)
            self.assertEqual(len(raw),CLIP_FRAMES*WIDTH*HEIGHT*3)
    def test_reject_wrong_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'tiny.mp4';p.write_bytes(b'fake')
            with self.assertRaises(ValueError):ffmpeg_decode_clip(p,0,1,width=128)

if __name__=='__main__':unittest.main()
