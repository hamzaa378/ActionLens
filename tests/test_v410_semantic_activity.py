import sys, unittest, tempfile, shutil, subprocess, copy
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import semantic_activity_v410 as v
from test_v400_intelligence import cells,rows,frames,motion
from actionlens.training_cohort_v160 import file_digest,write_report

N={i:{'key':x} for i,x in enumerate(['bread','cup','knife','coffee','sink','pan','bag'])};V={i:{'key':str(i)} for i in range(5)}
def rel(samples):return v.prev.reliability(samples)
class TestV410(unittest.TestCase):
    def test_group(self):self.assertEqual(v.noun_group(1,N),'beverage');self.assertEqual(v.noun_group(99,N),'other')
    def test_exact_group(self):self.assertEqual(v.noun_group(1,{1:{'key':'cupboard'}}),'storage')
    def test_calibration_monotone(self):
        p=v.fit_bins([rel([(.1,True),(.2,False),(.8,True)])]);self.assertEqual(p,sorted(p));self.assertEqual(len(p),10)
    def test_calibration_brier(self):self.assertAlmostEqual(v.score_bins(rel([(.1,True),(.1,False)]),[.5]*10)['brier'],.25)
    def test_invalid_bins(self):
        r=rel([(.1,True)]);r['bins'][1]['accuracy']=.4
        with self.assertRaises(ValueError):v.fit_bins([r])
    def test_crossfit(self):
        r={'status':'TRAIN_V400_COMPLETE_NO_PROMOTION','independent_test':False,'plan_sha256':'test','per_video':{f'P0{i}_01':{'reliability':{k:rel([(.2,i%2==0),(.8,True)]) for k in ('reference','candidate')}} for i in range(3)}};a=v.crossfit(r);self.assertEqual(len(a['policies']['reference']['folds']),3);self.assertEqual(a['policies']['reference']['count'],6)
        q=copy.deepcopy(r);q['per_video']['P00_01']['reliability']['reference']=rel([(.2,False),(.8,False)]);self.assertEqual(v.crossfit(q)['policies']['reference']['folds'][0]['mapping'],a['policies']['reference']['folds'][0]['mapping'])
    def test_chapters_partition(self):
        a=v.activities(cells(),40,N,V);self.assertEqual(a[0]['start'],0);self.assertEqual(a[-1]['end'],40);self.assertTrue(all(x['end']==y['start'] for x,y in zip(a,a[1:])))
    def test_task_summary(self):
        p=v.task_summary(cells(),40,.15,N,V);self.assertGreater(p['selected_seconds'],0);self.assertLessEqual(p['selected_seconds'],6+1e-8);self.assertEqual(p,v.task_summary(cells(),40,.15,N,V));self.assertIn('chapter_completeness',p['decisions'][0]['components'])
    def test_multi_ratio(self):
        for ratio in (.05,.1,.3):self.assertLessEqual(v.task_summary(cells(),40,ratio,N,V)['selected_seconds'],40*ratio+1e-7)
    def test_edit_sort(self):self.assertEqual(v.validate_edit([{'start':3,'end':4},{'start':0,'end':1}],40,.15)[0]['start'],0)
    def test_edit_invalid(self):
        for x in ([{'start':0,'end':7}],[{'start':0,'end':2},{'start':1,'end':3}],[{'start':float('nan'),'end':2}],[{'start':-1,'end':2}],[]):
            with self.assertRaises(ValueError):v.validate_edit(x,40,.15)
    def test_overlap_union(self):
        a=v.interval_f1([{'start':0,'end':3},{'start':2,'end':4}],[{'start':2,'end':6}],10);self.assertAlmostEqual(a['f1'],.5)
    def test_human_overlap(self):
        a=v.human_overlap({'schema':'actionlens-human-intervals-v1','duration':10,'prediction':[{'start':0,'end':2}],'reviewers':{'R1':[{'start':0,'end':2}],'R2':[{'start':2,'end':4}]}});self.assertEqual(a['macro_f1'],.5);self.assertFalse(a['independent_test'])
    def test_analyze_common(self):
        r=v.prev.analyze(rows(20),frames(20),motion(20),20,N,.15,[{'start':0,'end':3}]);r['duration']=20;a=v.analyze(r,N,V,.15);self.assertEqual(a['plans']['reference']['segments'],r['plans']['reference']['segments']);self.assertEqual(len({m['predicted_events'] for m in a['common_reference_metrics'].values()}),1)
    def test_review(self):
        r=v.prev.analyze(rows(20),frames(20),motion(20),20,N,.15,[{'start':0,'end':3}]);r['duration']=20;a=v.analyze(r,N,V,.15);s=v.review(Path(tempfile.gettempdir()).resolve() / 'source.mp4',a,{'task_aware':{}},{'release':'0.41'},[]);self.assertIn('actionlens-edit-v1',s);self.assertIn('task_aware.mp4',s);self.assertIn('Common reference timeline',s)
    def test_review_relative_media_uri(self):
        r=v.prev.analyze(rows(20),frames(20),motion(20),20,N,.15,[{'start':0,'end':3}]);r['duration']=20;a=v.analyze(r,N,V,.15)
        for media in (Path('relative source #1.mp4'), Path('/tmp/source.mp4')):
            with self.subTest(media=media):
                s=v.review(media,a,{}, {'release':'0.41'},[])
                self.assertIn('src="'+media.resolve().as_uri()+'"',s)
        self.assertIn('%20', Path('relative source #1.mp4').resolve().as_uri())
        self.assertIn('%23', Path('relative source #1.mp4').resolve().as_uri())
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_build_audit_edit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'source.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=20','-f','lavfi','-i','sine=frequency=440','-t','20','-c:v','libx264','-c:a','aac',str(src)],check=True,timeout=60);d=v.prev.probe_video(src)['duration_seconds'];base=root/'outputs/v400/base';base.mkdir(parents=True);old=root/'outputs/v390/old';old.mkdir(parents=True);write_report(old/'plan.json',{'identity':{}});r=v.prev.analyze(rows(20),frames(20),motion(20),20,N,.15,[{'start':0,'end':3}]);r.update(duration=d,detector_enabled=False);write_report(base/'report.json',r);write_report(base/'plan.json',{'base_job':'old'});v.prev.manifest(base);h=file_digest(src)
            with patch.object(v.prev,'audit',return_value={}),patch.object(v.prev,'vocabulary',return_value=(V,N)),patch.object(v.shutil,'disk_usage',return_value=shutil._ntuple_diskusage(10**12,0,10**12)):
                a=v.build(root,src,'base','out',.15,('reference','task_aware'));self.assertEqual(a,v.audit(root,src,'out'));self.assertEqual(len(a['rendered']),2);w=root/'outputs/v410/out';p=v.read_json(w/'plan.json');e=root/'edit.json';write_report(e,{'schema':'actionlens-edit-v1','plan_sha256':v.canonical_sha(p),'segments':[{'start':0,'end':2}]});b=v.render_edit(root,src,'out',e,'edited');self.assertTrue(b['summary_has_audio']);self.assertLessEqual(b['actual_seconds'],3);self.assertEqual(file_digest(src),h)
                (w/'review.html').write_text('tamper')
                with self.assertRaises(ValueError):v.audit(root,src,'out')
if __name__=='__main__':unittest.main()
