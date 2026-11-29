from __future__ import annotations
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens.video_baseline import (FrameSample,mean_difference,score_frames,make_candidates,
  choose_highlights,decode_gray_samples,encode_highlights,summarize,VideoPipelineError)

class VideoBaselineTests(unittest.TestCase):
    def test_difference(self):
        self.assertEqual(mean_difference(b'\x00\xff',b'\xff\x00'),1.0)
        self.assertEqual(mean_difference(b'\x11\x12',b'\x11\x12'),0.0)
        with self.assertRaises(ValueError):mean_difference(b'aa',b'a')
    def test_score_and_candidates(self):
        frames=[FrameSample(0.0,b'\x00'*16),FrameSample(1.0,b'\xff'*16),FrameSample(2.0,b'\xff'*16)]
        ranks=score_frames(frames)
        self.assertEqual(len(ranks),3)
        self.assertGreater(ranks[1]['score'],ranks[2]['motion'])
        cand=make_candidates(ranks,3,window=2,stride=1)
        self.assertEqual(len(cand),3)
        self.assertTrue(all(x['end']<=3 for x in cand))
    def test_selection_nonoverlap_and_budget(self):
        c=[{'start':0,'end':4,'importance':.8},{'start':2,'end':6,'importance':.99},
           {'start':6,'end':10,'importance':.9},{'start':10,'end':14,'importance':.7}]
        h=choose_highlights(c,40,ratio=.15)
        self.assertAlmostEqual(sum(x['end']-x['start'] for x in h),6)
        self.assertTrue(all(a['end']<=b['start'] for a,b in zip(h,h[1:])))
    def test_budget_not_exceeded_with_partial(self):
        c=[{'start':0,'end':4,'importance':1},{'start':5,'end':9,'importance':.8}]
        h=choose_highlights(c,30,.15)
        self.assertAlmostEqual(sum(x['end']-x['start'] for x in h),4.5)
    def test_invalid(self):
        with self.assertRaises(ValueError):choose_highlights([],20,0)
        with self.assertRaises(ValueError):make_candidates([],0)
    def test_missing_tools_or_media(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(VideoPipelineError):summarize(Path(temp)/'missing.mp4',Path(temp)/'out')
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg not available')
    def test_real_audio_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); src=root/'audio.mp4'
            cmd=['ffmpeg','-hide_banner','-loglevel','error',
                 '-f','lavfi','-i','testsrc2=size=160x96:rate=12:duration=6',
                 '-f','lavfi','-i','sine=frequency=440:duration=6',
                 '-c:v','mpeg4','-q:v','5','-c:a','aac','-shortest',str(src)]
            subprocess.run(cmd,check=True,capture_output=True)
            result=summarize(src,root/'out')
            self.assertTrue(result['diagnostics']['source_probe']['has_audio'])
            self.assertTrue(result['diagnostics']['export_probe']['has_audio'])
            self.assertLessEqual(result['diagnostics']['highlight_seconds_selected'],.901)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg not available')
    def test_real_decode_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            src=root/'smoke.mp4'
            cmd=['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i',
                 'testsrc2=size=160x96:rate=12:duration=8', '-c:v','mpeg4','-q:v','5',str(src)]
            subprocess.run(cmd,check=True,capture_output=True)
            samples=decode_gray_samples(src,'ffmpeg',fps=1.0)
            self.assertEqual(len(samples),8)
            self.assertTrue(all(a.timestamp<b.timestamp for a,b in zip(samples,samples[1:])))
            result=summarize(src,root/'outputs')
            data=json.loads(Path(result['json']).read_text(encoding='utf-8'))
            self.assertEqual(data['actions'],[])
            self.assertEqual(data['label'],'UNCLASSIFIED_BASELINE')
            self.assertLessEqual(sum(x['end']-x['start'] for x in data['highlights']),8*.15+.001)
            self.assertTrue(result['video'].stat().st_size>0)
            self.assertEqual(result['diagnostics']['status'],'BASELINE_ONLY_NOT_CHALLENGE_READY')

if __name__=='__main__':unittest.main()
