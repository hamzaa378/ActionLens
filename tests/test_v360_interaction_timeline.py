import unittest,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import interaction_timeline_v360 as m
from actionlens.video_baseline import FrameSample
from actionlens.epic_actions import Action
from actionlens.dense_localization_v230 import grid

def probs(a=.8,b=.2):
    v=[0.]*97;n=[0.]*300;v[1]=1.;n[2]=a;n[3]=b;return [v+n for _ in range(3)]
def records(d=12.):return [{'interval':list(x),'probabilities':probs()} for x in grid(d,1.)]
def motion(d=12):return [{'time':i,'global_change':0.,'lower_change':0.,'relative_lower_change':0.} for i in range(d)]
def dense(d=12):return m.dense_rows(records(d),d,motion(d))
def ev(a,b,n=2,c=.6,x=.01):return {'start':a,'end':b,'verb_class':1,'noun_class':n,'confidence':c,'motion':x}
class TestInteraction(unittest.TestCase):
    def test_static(self):self.assertEqual(m.motion_profile([FrameSample(i,bytes(2304)) for i in range(2)])[1]['relative_lower_change'],0)
    def test_lower(self):self.assertAlmostEqual(m.motion_profile([FrameSample(0,bytes(2304)),FrameSample(1,bytes(1152)+bytes([255])*1152)])[1]['relative_lower_change'],.5)
    def test_global(self):self.assertEqual(m.motion_profile([FrameSample(0,bytes(2304)),FrameSample(1,bytes([255])*2304)])[1]['relative_lower_change'],0)
    def test_frames(self):
        for f in ([FrameSample(0,b'')],[FrameSample(0,bytes(2304)),FrameSample(0,bytes(2304))]):
            with self.assertRaises(ValueError):m.motion_profile(f)
    def test_partition(self):
        r=dense();self.assertEqual(r[0]['start'],0);self.assertEqual(r[-1]['end'],12);self.assertTrue(all(a['end']==b['start'] for a,b in zip(r,r[1:])))
    def test_missing_grid(self):
        with self.assertRaises(ValueError):m.dense_rows(records()[:-1],12,motion())
    def test_wrong_interval(self):
        r=records();r[0]['interval']=[0,3]
        with self.assertRaises(ValueError):m.dense_rows(r,12,motion())
    def test_missing_motion(self):
        with self.assertRaises(ValueError):m.dense_rows(records(),12,motion()[:2])
    def test_bridge(self):
        r=records();r[4]['probabilities']=probs(.45,.55);out=m.dense_rows(r,12,motion());self.assertTrue(out[4]['changed']);self.assertEqual(out[4]['candidate']['noun_class'],2)
    def test_high_margin(self):
        r=records();r[4]['probabilities']=probs(.1,.9);self.assertFalse(m.dense_rows(r,12,motion())[4]['changed'])
    def test_disagree(self):
        r=records();r[4]['probabilities']=probs(.45,.55);r[5]['probabilities']=probs(.1,.9);self.assertFalse(m.dense_rows(r,12,motion())[4]['changed'])
    def test_no_mutation(self):
        r=records();import copy;before=copy.deepcopy(r);m.dense_rows(r,12,motion());self.assertEqual(r,before)
    def test_event_merge(self):
        v=m.events(dense(),'reference');self.assertEqual(len(v),1);self.assertEqual(v[0]['end'],12);self.assertAlmostEqual(v[0]['confidence'],.8)
    def test_event_split(self):
        r=records();r[4]['probabilities']=probs(.1,.9);self.assertEqual(len(m.events(m.dense_rows(r,12,motion()),'reference')),3)
    def test_budget(self):
        for mode in ('confidence','diverse_motion'):
            s=m.select_summary([ev(0,60)],60,mode);self.assertAlmostEqual(s['selected_seconds'],9);self.assertTrue(s['budget_filled_within_one_second']);self.assertTrue(all(x['end']-x['start']<=6+1e-8 for x in s['segments']))
    def test_determinism(self):
        e=[ev(0,30),ev(30,60,3)];self.assertEqual(m.select_summary(e,60,'diverse_motion'),m.select_summary(e,60,'diverse_motion'))
    def test_gap(self):
        with self.assertRaises(ValueError):m.select_summary([ev(0,10),ev(11,30)],30,'confidence')
    def test_nonfinite(self):
        with self.assertRaises(ValueError):m.select_summary([ev(0,30,c=math.nan)],30,'confidence')
    def test_too_short(self):self.assertEqual(m.select_summary([ev(0,2)],2,'confidence')['selected_seconds'],0)
    def test_diversity(self):
        e=[ev(0,30,2,.7),ev(30,60,3,.65)];self.assertGreaterEqual(m.select_summary(e,60,'diverse_motion')['distinct_pairs'],m.select_summary(e,60,'confidence')['distinct_pairs'])
    def test_gt_posthoc(self):
        r=dense();e={k:m.events(r,k) for k in ('reference','candidate')};s={'test':m.select_summary(e['reference'],12,'confidence')};g=[Action('P02_01','a',0,12,'take','cup',1,2)];a=m.evaluate(r,e,s,g,'P02_01',12);self.assertEqual(a['correct']['reference'],12);self.assertIsNone(a['summary_annotation_coverage']['test']['human_summary_f1'])
    def test_wrong_gt(self):
        with self.assertRaises(ValueError):m.evaluate(dense(),{}, {},[], 'P02_01',12)
    def test_complete_run_audit_and_tamper(self):
        import tempfile
        from unittest.mock import patch
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();vid='P22_103';media=root/'original.mp4';media.write_bytes(b'fake media')
            ann=root/m.ANNOTATION_REL;ann.parent.mkdir(parents=True,exist_ok=True);ann.write_text('synthetic labels')
            ck=root/m.CHECKPOINT_REL;ck.parent.mkdir(parents=True,exist_ok=True);ck.write_bytes(b'fake weights')
            e={'video_id':vid,'participant_id':'P22','role':'additional_train','duration':12.,'media_sha256':m.file_digest(media)}
            p={'all_roles':{vid:'additional_train'}};cp=m.cache.target(root,e,m.third.DIR);cp.parent.mkdir(parents=True,exist_ok=True)
            m.write_json(cp,m.cache.envelope(p,e,records(),1.))
            sp={'v320_plan_sha256':m.canonical_sha(p),'annotation_sha256':m.file_digest(ann),'checkpoint_sha256':m.file_digest(ck),'videos':[{'entry':e,'cache_sha256':m.file_digest(cp)}]}
            for path,obj in ((root/m.third.PLAN,p),(root/m.spatial.PLAN,sp)):
                path.parent.mkdir(parents=True,exist_ok=True);m.write_json(path,obj)
            g=[Action(vid,'a',0,12,'take','cup',1,2)]
            frames=[FrameSample(i,bytes(2304)) for i in range(12)]
            with ExitStack() as stack:
                stack.enter_context(patch.object(m.stageb,'run',return_value={'status':'TRAIN_ADAPTIVE_SPATIAL_COMPLETE_NO_PROMOTION'}))
                stack.enter_context(patch.object(m.stageb,'FROZEN_V340',m.canonical_sha(sp)))
                stack.enter_context(patch.object(m,'require_video_tools',return_value=('ffmpeg','ffprobe')))
                stack.enter_context(patch.object(m.cache.acq,'paths',return_value=media))
                stack.enter_context(patch.object(m,'decode_gray_samples',return_value=frames))
                stack.enter_context(patch.object(m,'read_actions',return_value=g))
                a=m.run(root,'run');b=m.run(root,'audit');self.assertEqual(a,b);self.assertEqual(a['aggregate']['anchors'],12)
                self.assertEqual(a['aggregate']['summary_comparison']['reference_confidence']['annotation_count'],1)
                (root/m.OUT/'review.html').write_text('tampered')
                with self.assertRaises(ValueError):m.run(root,'audit')
                self.assertEqual(media.read_bytes(),b'fake media')
    def test_ffmpeg_smoke(self):
        import tempfile,subprocess,shutil
        ffmpeg,ffprobe=shutil.which('ffmpeg'),shutil.which('ffprobe')
        if not ffmpeg or not ffprobe:self.skipTest('FFmpeg/FFprobe not installed')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);src=p/'input.mp4';out=p/'summary.mp4'
            subprocess.run([ffmpeg,'-v','error','-f','lavfi','-i','testsrc2=size=160x90:rate=10:duration=12','-c:v','libx264','-pix_fmt','yuv420p',str(src)],check=True,timeout=30)
            sha=m.file_digest(src);frames=m.decode_gray_samples(src,ffmpeg);rows=m.dense_rows(records(),12.,m.motion_profile(frames))
            s=m.select_summary(m.events(rows,'reference'),12.,'diverse_motion');m.encode_highlights(src,out,s['segments'],ffmpeg)
            meta=m.probe_video(out,ffprobe);self.assertLessEqual(abs(meta['duration_seconds']-s['selected_seconds']),.21);self.assertEqual(m.file_digest(src),sha)
if __name__=='__main__':unittest.main()
