import sys, unittest, tempfile, shutil, subprocess, copy
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens import render_reuse_v420 as fast
from actionlens.training_cohort_v160 import write_report,file_digest,canonical_sha

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class TestRenderReuse(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.media=self.root/'source.mp4'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=20','-f','lavfi','-i','sine=frequency=440','-t','20','-c:v','libx264','-c:a','aac',str(self.media)],check=True,timeout=60)
        self.d=fast.prev.probe_video(self.media)['duration_seconds'];self.ratio=.15;self.h=file_digest(self.media);self.s=[{'start':0,'end':3}];self.plans={'reference':{'segments':self.s},'adaptive':{'segments':copy.deepcopy(self.s)}};self.base=self.root/'base';self.base.mkdir();self.stage=self.root/'stage';self.stage.mkdir()
    def seed(self):
        seg=[{**self.s[0],'confidence':.9}];r=fast.prev.render(self.media,self.base/'reference.mp4',seg,self.d,self.ratio,'ffmpeg','ffprobe');write_report(self.base/'plan.json',{'source_sha256':self.h,'ratio':self.ratio});write_report(self.base/'report.json',{'duration':self.d,'plans':{'reference':{'segments':seg}}});write_report(self.base/'receipts.json',{'reference':r});return r
    def run_many(self,**kw):
        return fast.render_many(self.media,self.stage,self.plans,tuple(self.plans),self.d,self.ratio,'ffmpeg','ffprobe',self.h,**kw)
    def test_duplicate(self):
        r,p=self.run_many();self.assertEqual((p['encoded_count'],p['reused_count']),(1,1));self.assertEqual(r['reference'],r['adaptive']);self.assertEqual(file_digest(self.stage/'reference.mp4'),file_digest(self.stage/'adaptive.mp4'));self.assertEqual(file_digest(self.media),self.h)
    def test_audited_base(self):
        old=self.seed();r,p=self.run_many(base=self.base);self.assertEqual((p['encoded_count'],p['reused_count']),(0,2));self.assertEqual(r['reference']['summary_sha256'],old['summary_sha256']);self.assertEqual(r['reference']['segments_sha256'],canonical_sha(self.s));self.assertNotEqual(r['reference']['segments_sha256'],old['segments_sha256']);self.assertEqual(p['variants']['reference']['operation'],'audited_v400:reference');(self.stage/'reference.mp4').write_bytes(b'changed');self.assertEqual(file_digest(self.base/'reference.mp4'),old['summary_sha256']);self.assertEqual(file_digest(self.stage/'adaptive.mp4'),old['summary_sha256'])
    def test_different_interval(self):
        self.seed();self.plans['adaptive']['segments']=[{'start':1,'end':4}];r,p=self.run_many(base=self.base);self.assertEqual((p['encoded_count'],p['reused_count']),(1,1));self.assertNotEqual(r['reference']['segments_sha256'],r['adaptive']['segments_sha256'])
    def test_wrong_ratio(self):
        self.seed();self.ratio=.2;r,p=self.run_many(base=self.base);self.assertEqual((p['encoded_count'],p['reused_count']),(1,1))
    def test_tampered_media(self):
        self.seed();(self.base/'reference.mp4').write_bytes(b'tamper');
        with self.assertRaises(ValueError):self.run_many(base=self.base)
    def test_force_render_parity(self):
        r,p=self.run_many(reuse=False);self.assertEqual((p['encoded_count'],p['reused_count']),(2,0));self.assertEqual(r['reference'],r['adaptive']);self.assertTrue(r['reference']['summary_has_audio']);self.assertLessEqual(r['reference']['actual_seconds'],self.d*self.ratio)
    def test_invalid_plan(self):
        self.plans['reference']['segments']=[{'start':0,'end':4}];
        with self.assertRaises(ValueError):self.run_many()
if __name__=='__main__':unittest.main()
