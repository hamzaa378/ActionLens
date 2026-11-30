import json, sys, tempfile, unittest, shutil, subprocess
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from actionlens import custom_video_v390 as v, interaction_timeline_v360 as d
from actionlens.training_cohort_v160 import file_digest,read_json,write_report


def cells(n=40):
    return [{'start':i,'end':i+1,'verb_class':i//4%5,'noun_class':i//4%7,'confidence':.4+.1*(i//4%5),'motion':.2,'interaction':.1} for i in range(n)]

def probs(a,b):
    p=[0.]*397;p[1]=.9;p[2]=.1;p[97+3]=.9;p[97+4]=.1;return p

class QualityTests(unittest.TestCase):
    def test_budget(self):
        p=v.quality_optimize(cells(),40);self.assertLessEqual(p['selected_seconds'],6.0000001);self.assertLess(p['unused_seconds'],1.000001)
    def test_order(self):
        p=v.quality_optimize(cells(),40);self.assertTrue(all(a['end']<=b['start'] for a,b in zip(p['segments'],p['segments'][1:])))
    def test_deterministic(self):self.assertEqual(v.quality_optimize(cells(),40),v.quality_optimize(cells(),40))
    def test_balanced(self):self.assertLessEqual(v.quality_optimize(cells(),40,True)['selected_seconds'],6.0000001)
    def test_explain(self):
        p=v.quality_optimize(cells(),40);self.assertTrue(all(0<=s['predicted_event_completeness']<=1.000001 for s in p['decisions']))
    def test_gap_rejected(self):
        c=cells();c[2]['start']+=.1
        with self.assertRaises(ValueError):v.quality_optimize(c,40)
    def test_nan_rejected(self):
        c=cells();c[2]['confidence']=float('nan')
        with self.assertRaises(ValueError):v.quality_optimize(c,40)
    def test_short_video(self):self.assertGreater(v.quality_optimize(cells(10),10)['selected_seconds'],0)
    def test_long_run(self):
        c=cells();c=[{**x,'verb_class':1,'noun_class':2} for x in c];self.assertGreater(v.quality_optimize(c,40)['selected_seconds'],0)
    def test_input_unchanged(self):
        c=cells();before=json.dumps(c);v.quality_optimize(c,40);self.assertEqual(json.dumps(c),before)
    def test_no_detector(self):self.assertEqual(v.detection_assets(ROOT,False),{'mode':'disabled'})
    def test_lock(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'lock'
            with v.lock(p):
                with self.assertRaises(ValueError):
                    with v.lock(p):pass
            self.assertFalse(p.exists())
    def test_cache_resume(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);r=v.records_for(p,{'id':1},10,probs)
            def forbidden(*args):raise AssertionError('unexpected inference')
            self.assertEqual(r,v.records_for(p,{'id':1},10,forbidden))
    def test_cache_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);v.records_for(p,{'id':1},10,probs);r=read_json(p/'recognition_cache.json');r['records'][0]['interval']=[1,2];write_report(p/'recognition_cache.json',r)
            with self.assertRaises(ValueError):v.records_for(p,{'id':1},10,probs)
    def test_cache_identity(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);v.records_for(p,{'id':1},10,probs)
            with self.assertRaises(ValueError):v.records_for(p,{'id':2},10,probs)
    def test_invalid_job(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'v.mp4';p.write_bytes(b'x')
            with self.assertRaises(ValueError):v.run_custom(ROOT,p,'../bad')
    def test_missing_source(self):
        with self.assertRaises(ValueError):v.run_custom(ROOT,Path('nonexistent.mp4'),'demo')
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_custom_render_and_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);media=root/'input.mp4';ckpt=root/'ckpt';ckpt.write_bytes(b'fake')
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=20','-f','lavfi','-i','sine=frequency=440:sample_rate=44100','-t','12','-c:v','libx264','-c:a','aac',str(media)],check=True,timeout=60)
            sha=file_digest(media);verbs={1:{'key':'take'}};nouns={3:{'key':'cup'}};model={'checkpoint_sha256':file_digest(ckpt)}
            with patch.object(v,'native_assets',return_value=(ckpt,root,'cpu',verbs,nouns,model)),patch.object(v,'native_predict',return_value=probs),patch.object(v.shutil,'disk_usage',return_value=shutil._ntuple_diskusage(100*1024**3,0,100*1024**3)):
                r=v.run_custom(root,media,'demo',with_detector=False,policy='quality_balanced')
                self.assertEqual(file_digest(media),sha);self.assertTrue(r['summary_has_audio']);self.assertLessEqual(r['actual_seconds'],1.8)
                self.assertEqual(v.audit_custom(root,'demo',media)['status'],'V390_CUSTOM_INTEGRITY_PASS_NOT_ACCURACY_VALIDATED')
                with self.assertRaises(ValueError):v.run_custom(root,media,'demo',with_detector=False,policy='quality_balanced')
                (root/'outputs/v390/demo/review.html').write_text('tampered')
                with self.assertRaises(ValueError):v.audit_custom(root,'demo',media)
if __name__=='__main__':unittest.main()
