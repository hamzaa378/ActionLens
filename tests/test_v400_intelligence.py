import sys,unittest,tempfile,subprocess,shutil,math,copy,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import intelligence_v400 as v
from actionlens.training_cohort_v160 import file_digest,write_report,read_json
from actionlens.video_baseline import FrameSample

def cells(n=40):return [{'start':i,'end':i+1,'verb_class':i//4%5,'noun_class':i//4%7,'confidence':.4+.1*(i//4%5),'motion':.2,'interaction':.1} for i in range(n)]
def motion(n):return [dict(time=i,dx=0.,dy=0.,accepted=False,global_change=0.,lower_change=0.,relative_lower_change=0.,residual=0.) for i in range(n)]
def frames(n):return [{'time':i,'hands':[[[.4,.4]]*21],'objects':[{'label':'cup','score':.8,'box':[.3,.3,.5,.5]}]} for i in range(n)]
def rows(n):
    return [{'index':i,'window':[i,i+1],'center':i+.5,'start':i,'end':i+1,'reference':{'verb_class':i//4%5,'noun_class':3,'confidence':.8},'candidate':{'verb_class':i//4%5,'noun_class':3,'confidence':.8},'motion':motion(1)[0]} for i in range(n)]
class TestV400(unittest.TestCase):
    def test_translation(self):
        a=np.random.default_rng(42).random((36,64));b=np.roll(a,(2,-3),axis=(0,1));x=v.translation(a,b);self.assertTrue(x['accepted']);self.assertAlmostEqual(x['dx'],-3/64);self.assertAlmostEqual(x['dy'],2/36);self.assertLess(x['residual'],1e-6)
    def test_flat(self):self.assertFalse(v.translation(np.zeros((36,64)),np.ones((36,64)))['accepted'])
    def test_identical(self):
        a=np.random.default_rng(1).random((36,64));self.assertFalse(v.translation(a,a)['accepted'])
    def test_invalid_motion(self):
        with self.assertRaises(ValueError):v.translation(np.ones((4,4)),np.ones((4,4)))
    def test_tracks(self):
        r,t=v.tracks(frames(4),4);self.assertEqual(len(t),1);self.assertEqual(t[0]['observations'],4);self.assertGreater(r[1]['support'],r[0]['support'])
    def test_gap(self):
        f=frames(4);f[1]['objects']=[];r,t=v.tracks(f,4);self.assertEqual(len(t),1);self.assertEqual(r[2]['observations'][0]['streak'],1)
    def test_one_to_one(self):
        f=frames(2);f[1]['objects']*=2;r,t=v.tracks(f,2);self.assertEqual(len({o['track_id'] for o in r[1]['observations']}),2)
    def test_person_excluded(self):
        f=frames(2);f[0]['objects'][0]['label']='person';r,_=v.tracks(f,2);self.assertEqual(r[0]['observations'],[])
    def test_large_box(self):
        f=frames(2);f[1]['objects'][0]['box']=[0,0,1,1];r,_=v.tracks(f,2);self.assertLess(r[1]['support'],.3)
    def test_soft_refine(self):
        r=rows(2);r[0]['candidate']={'verb_class':2,'noun_class':3,'confidence':.65};a,ch=v.refine(r,[],{});self.assertEqual(len(ch),1)
    def test_weak_refine_rejected(self):
        r=rows(2);r[0]['candidate']={'verb_class':2,'noun_class':3,'confidence':.4};a,ch=v.refine(r,[],{});self.assertFalse(ch)
    def test_boundary(self):
        r=rows(8);m=motion(8);m[4]['residual']=.25;m[4]['global_change']=.25;a,c=v.refine_boundaries(r,m);self.assertTrue(c);self.assertEqual(a[3]['end'],a[4]['start']);self.assertEqual(r[3]['end'],4)
    def test_budget(self):
        for ratio in (.05,.15,.30):
            for policy in v.POLICIES:
                p=v.optimize(cells(),40,ratio,policy);self.assertLessEqual(p['selected_seconds'],40*ratio+1e-7);self.assertLess(p['unused_seconds'],1)
    def test_short_budget(self):self.assertAlmostEqual(v.optimize(cells(10),10,.05,'balanced')['selected_seconds'],.5)
    def test_ratio_rejected(self):
        with self.assertRaises(ValueError):v.optimize(cells(),40,.31,'balanced')
    def test_deterministic(self):self.assertEqual(v.optimize(cells(),40,.15,'balanced'),v.optimize(cells(),40,.15,'balanced'))
    def test_explain(self):
        p=v.optimize(cells(),40,.15,'event_coverage');self.assertTrue(all('completeness' in s['components'] for s in p['decisions']))
    def test_metrics_overlap(self):
        with self.assertRaises(ValueError):v.metrics(cells(),[{'start':1,'end':3},{'start':2,'end':4}],40,.15)
    def test_reliability(self):
        a=v.reliability([(.8,True),(.2,False)]);self.assertAlmostEqual(a['ece'],.2);self.assertAlmostEqual(a['brier'],.04)
    def test_analyze_reference(self):
        a=v.analyze(rows(20),frames(20),motion(20),20,{3:{'key':'cup'}},.15,[{'start':0,'end':3}]);self.assertTrue(a['plans']['reference']['historical_reference']);self.assertEqual(len(a['plans']),4)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'a.txt').write_text('x');v.manifest(p);self.assertEqual(len(v.verify(p)),1);(p/'a.txt').write_text('y')
            with self.assertRaises(ValueError):v.verify(p)
    def test_holdout_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p={'all_roles':{'P30_101':'additional_train'}};sp={'v320_plan_sha256':v.canonical_sha(p)};write_report(root/v.dense.third.PLAN,p);write_report(root/v.dense.spatial.PLAN,sp);f=root/'P30_102.MP4';f.touch()
            with patch.object(v.dense.stageb,'FROZEN_V340',v.canonical_sha(sp)):
                with self.assertRaises(ValueError):v.holdout_plan(root,[f])
    def test_blind_pack(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);j=p/'outputs/v400/job';j.mkdir(parents=True);write_report(j/'plan.json',{'render_policies':['reference','balanced'],'source_sha256':'x'});(j/'reference.mp4').write_bytes(b'a');(j/'balanced.mp4').write_bytes(b'b');v.manifest(j);pack=Path(v.blind_pack(p,'job','R01',42));self.assertTrue((pack/'reviewer/clip_01.mp4').exists());self.assertFalse((pack/'reviewer/PRIVATE_mapping.json').exists());
            with self.assertRaises(ValueError):v.collect_ratings(pack)
            (pack/'reviewer/ratings.csv').write_text('reviewer_code,clip_code,relevance,completeness,coherence,low_redundancy,audio_continuity,notes\nR01,clip_01,4,3,4,5,3,ok\nR01,clip_02,5,4,3,4,5,ok\n');self.assertEqual(len(v.collect_ratings(pack)['ratings']),2)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_real_render(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);src=p/'input.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=20','-f','lavfi','-i','sine=frequency=440','-t','12','-c:v','libx264','-c:a','aac',str(src)],check=True,timeout=60);h=file_digest(src);d=v.probe_video(src)['duration_seconds'];r=v.render(src,p/'summary.mp4',[{'start':0,'end':1.2},{'start':4,'end':5.2}],d,.20,'ffmpeg','ffprobe');self.assertLessEqual(r['actual_seconds'],d*.20);self.assertTrue(r['summary_has_audio']);self.assertEqual(file_digest(src),h)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_reuse_integration(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);src=p/'input.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=20','-t','12','-c:v','libx264',str(src)],check=True,timeout=60);d=v.probe_video(src)['duration_seconds'];base=p/'outputs/v390/base';base.mkdir(parents=True);identity={'duration':d,'media_sha256':file_digest(src),'detector':{'mode':'disabled'}};write_report(base/'plan.json',{'identity':identity});write_report(base/'receipt.json',{});write_report(base/'recognition_cache.json',{'records':[]});write_report(base/'report.json',{'plans':{'reference_diverse_motion':{'segments':[{'start':0,'end':1.8}]}}});
            with patch.object(v.old,'audit_custom',return_value={}),patch.object(v,'vocabulary',return_value=({i:{'key':str(i)} for i in range(97)},{3:{'key':'cup'}})),patch.object(v.dense,'dense_rows',return_value=rows(12)),patch.object(v.shutil,'disk_usage',return_value=shutil._ntuple_diskusage(10**12,0,10**12)):
                a=v.build(p,src,'base','out',.15,('reference','balanced'));self.assertEqual(len(a['rendered']),2);self.assertEqual(v.audit(p,src,'out'),a)
                with self.assertRaises(ValueError):v.build(p,src,'base','out',.15)
                (p/'outputs/v400/out/review.html').write_text('tamper')
                with self.assertRaises(ValueError):v.audit(p,src,'out')
    def test_benchmark_replay(self):
        from actionlens.epic_actions import Action
        from actionlens.training_cohort_v160 import ANNOTATION_REL
        from contextlib import nullcontext
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);d=20.;vid='P30_101';media=p/'video.mp4';media.write_bytes(b'fixture');digest=file_digest(media);ann=p/ANNOTATION_REL;ann.parent.mkdir(parents=True);ann.write_text('mock annotation');vp=ann.parent/'EPIC_100_noun_classes.csv';vp.write_text('mock vocab');dp={'fixture':True};write_report(p/v.det.R/'plan.json',dp);write_report(p/v.sem.PLAN,{'vocab_sha256':file_digest(vp)});f=frames(20);write_report(p/v.det.R/('detections_'+vid+'.json'),{'identity':{'plan_sha256':v.canonical_sha(dp),'media_sha256':digest},'frames':f,'frames_sha256':v.canonical_sha(f)});local={vid:{'rows':rows(20),'summaries':{'reference_diverse_motion':{'segments':[{'start':0,'end':3}]}}}};entries={vid:{'media_sha256':digest,'duration':d}};sp={'annotation_sha256':file_digest(ann)};gt=[Action(vid,'a',0,4,'take','cup',0,3),Action(vid,'b',4,8,'put','cup',1,3)]
            with patch.object(v.det,'verified_baseline',return_value=(entries,local,{},sp)),patch.object(v.sem,'V370_PLAN',v.canonical_sha(dp)),patch.object(v.sem,'verify_manifest'),patch.object(v,'read_class_map',return_value={i:{'key':'cup'} for i in range(300)}),patch.object(v.dense.cache.acq,'run_lock',return_value=nullcontext()),patch.object(v.dense.cache.acq,'paths',return_value=media),patch.object(v,'decode_gray_samples',return_value=[]),patch.object(v,'motion_profile',return_value=motion(20)),patch('actionlens.epic_actions.read_actions',return_value=gt):
                r=v.benchmark(p,'run');self.assertEqual(r['aggregate']['eligible'],8);self.assertEqual(v.benchmark(p,'audit'),r);self.assertEqual(r['aggregate']['summary_comparison']['reference']['annotations_half_covered'],1)
                (p/'reports/v400/experiment/report.json').write_text('tampered')
                with self.assertRaises(ValueError):v.benchmark(p,'audit')
if __name__=='__main__':unittest.main()
