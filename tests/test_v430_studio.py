import sys,unittest,tempfile,subprocess,shutil,copy,math
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import studio_v430 as v,semantics_v430 as sem,artifacts_v430 as art
from actionlens.training_cohort_v160 import write_report,read_json,file_digest,canonical_sha
from test_v420_studio import base,recognition_records
from test_v410_semantic_activity import N,V
from test_v400_intelligence import cells,frames

class Semantics(unittest.TestCase):
    def test_verb_overrides_noun(self):
        for verb,noun in [('wash','cup'),('scrub','knife'),('dry','hand')]:self.assertEqual(sem.group({'verb_class':0,'noun_class':0},{0:{'key':noun}},{0:{'key':verb}}),'cleaning')
    def test_exact_verb(self):self.assertEqual(sem.group({'verb_class':0,'noun_class':1},N,{0:{'key':'washer'}}),'beverage')
    def test_fallback(self):self.assertEqual(sem.group({'verb_class':0,'noun_class':2},N,{0:{'key':'take'}}),'food_preparation')
    def test_cooking(self):self.assertEqual(sem.group({'verb_class':0,'noun_class':0},N,{0:{'key':'fry'}}),'cooking')
    def test_chapters(self):
        c=cells(40);a=sem.activities(c,40,N,{0:{'key':'wash'}});self.assertEqual(a[0]['start'],0);self.assertEqual(a[-1]['end'],40);self.assertTrue(all(x['end']==y['start'] for x,y in zip(a,a[1:])))
    def test_budgets(self):
        for ratio in (.05,.15,.30):
            a=sem.task_summary(cells(),40,ratio,N,V);self.assertLessEqual(a['selected_seconds'],40*ratio+1e-7);self.assertEqual(a,sem.task_summary(cells(),40,ratio,N,V))
    def test_preserve_legacy(self):
        b=base();rec=recognition_records(b['rows']);f=frames(20);old=v.v420.analyze(b,N,V,.15,rec,None,f);new,rows=sem.analyze(b,N,V,.15,rec,f)
        for k in v.v420.POLICIES:self.assertEqual(old['plans'][k],new['plans'][k]);self.assertEqual(old['common_reference_metrics'][k],new['common_reference_metrics'][k])
        self.assertEqual(old['recognition_events'],new['recognition_events']);self.assertEqual(old['adaptive_decision'],new['adaptive_decision']);self.assertEqual(v.prev.dense.events(rows,'candidate'),new['recognition_events'])
    def test_batch_probe(self):
        import importlib.util
        if not importlib.util.find_spec('torch'):self.skipTest('Torch unavailable')
        import torch
        from actionlens import batch_v430
        class Toy(torch.nn.Module):
            def forward(self,x):return torch.arange(397,dtype=x.dtype,device=x.device).repeat(len(x),1)
        x=[torch.zeros(1,24,224,224)]*3;r=batch_v430.compare(Toy(),x,'cpu',2);self.assertTrue(r['probabilities_bit_exact']);self.assertEqual(r['top1_pair_matches'],3);self.assertFalse(r['automatic_promotion'])
    def test_key_exact(self):
        x=[{'start':0.,'end':2.}];self.assertNotEqual(art.key('a',.15,x),art.key('a',.15,[{'start':0.,'end':2.00001}]));self.assertNotEqual(art.key('a',.15,x),art.key('a',.1,x));self.assertNotEqual(art.key('a',.15,x),art.key('b',.15,x));self.assertEqual(art.key('a',.15,x),art.key('a',.15,[{**x[0],'confidence':.9}]))

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class Integration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.media=self.root/'source.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=20','-f','lavfi','-i','sine=frequency=440','-t','20','-c:v','libx264','-c:a','aac',str(self.media)],check=True,timeout=60);self.d=v.prev.probe_video(self.media)['duration_seconds'];self.b=self.root/'outputs/v400/base';self.b.mkdir(parents=True);self.br=base();self.br['duration']=self.d;self.frames=frames(20);self.records=recognition_records(self.br['rows']);write_report(self.b/'plan.json',{'base_job':'old'});write_report(self.b/'report.json',self.br);v.prev.manifest(self.b);self.h=file_digest(self.media);self.mock=patch.object(v,'load_base',return_value=(self.b,self.br,N,V,self.records,self.frames));self.mock.start();self.addCleanup(self.mock.stop)
    def plan(self,j='demo'):
        return v.prepare(self.root,self.media,'base',j,.15)
    def render(self,j='demo',policies=('reference','adaptive'),force=False):return v.render(self.root,self.media,j,policies,force)
    def test_plan_only_and_audit(self):
        with patch.object(v.prev,'render',side_effect=AssertionError('must not encode')):self.plan();a=v.audit_plan(self.root,self.media,'demo')[0];self.assertEqual(a['status'],'V430_PLAN_REPLAY_PASS');self.assertFalse(list((self.root/'outputs/v430_plans/demo').glob('*.mp4')))
        self.assertIn('Play selected policy intervals',(self.root/'outputs/v430_plans/demo/review.html').read_text());self.assertEqual(self.h,file_digest(self.media))
    def test_plan_config_mismatch(self):
        self.plan();
        with self.assertRaises(ValueError):v.prepare(self.root,self.media,'base','demo',.10)
    def test_cross_job_exact_reuse(self):
        self.plan('first');a=self.render('first',('reference',));self.plan('second')
        with patch.object(v.prev,'render',side_effect=AssertionError('unexpected encode')):b=self.render('second',('reference',));self.assertEqual(b['performance']['encoded_count'],0)
        x=self.root/'outputs/v430';self.assertEqual(file_digest(x/'first/reference.mp4'),file_digest(x/'second/reference.mp4'));self.assertEqual(a['rendered'],b['rendered']);self.assertTrue(list((self.root/'reports/v430').glob('render_index_*.json')))
    def test_corrupt_candidate_falls_back(self):
        self.plan('first');self.render('first',('reference',));(self.root/'outputs/v430/first/reference.mp4').write_bytes(b'bad');self.plan('second');a=self.render('second',('reference',));self.assertEqual(a['performance']['encoded_count'],1);self.assertTrue(a['performance']['rejected_candidates'])
    def test_resume_after_failure(self):
        self.plan();original=v.prev.render;calls=[]
        def fail(media,out,*args):
            calls.append(out)
            if len(calls)==2:raise RuntimeError('synthetic interruption')
            return original(media,out,*args)
        with patch.object(v.prev,'render',side_effect=fail):
            with self.assertRaises(RuntimeError):self.render(policies=('reference','verb_task'),force=True)
        self.assertTrue((self.root/'outputs/v430_work/demo/reference/summary.mp4').is_file());self.assertFalse((self.root/'outputs/v430/demo').exists());r=self.render(policies=('reference','verb_task'),force=True);self.assertEqual(r['performance']['variants']['reference']['operation'],'resume');self.assertEqual(r['performance']['encoded_count'],1)
    def test_tampered_resume_rejected(self):
        self.plan();original=v.prev.render;calls=[]
        def fail(media,out,*args):
            calls.append(out)
            if len(calls)==2:raise RuntimeError('synthetic interruption')
            return original(media,out,*args)
        with patch.object(v.prev,'render',side_effect=fail):
            with self.assertRaises(RuntimeError):self.render(policies=('reference','verb_task'),force=True)
        (self.root/'outputs/v430_work/demo/reference/summary.mp4').write_bytes(b'bad')
        with self.assertRaises(ValueError):self.render(policies=('reference','verb_task'),force=True)
    def test_rendered_tamper(self):
        self.plan();self.render(policies=('reference',));(self.root/'outputs/v430/demo/report.json').write_text('{}')
        with self.assertRaises(ValueError):v.audit(self.root,self.media,'demo')
    def test_edit_plan_only(self):
        self.plan();p=read_json(self.root/'outputs/v430_plans/demo/plan.json');f=self.root/'edit.json';write_report(f,{'schema':'actionlens-edit-v1','plan_sha256':canonical_sha(p),'segments':[{'start':0,'end':2}]});r=v.edit(self.root,self.media,'demo',f,'edit');self.assertTrue(r['summary_has_audio']);self.assertLessEqual(r['actual_seconds'],3);self.assertEqual(file_digest(self.media),self.h)
    def test_encoding_study(self):
        from actionlens import encoding_v430 as enc
        ff,fp=v.prev.require_video_tools();r=enc.study(self.media,self.root/'study',[{'start':0.,'end':3.}],self.d,.15,ff,fp);self.assertFalse(r['automatic_promotion']);self.assertLessEqual(r['single_pass']['actual_seconds'],3);self.assertTrue(r['single_pass']['summary_has_audio']);self.assertEqual(self.h,file_digest(self.media))
    def test_cross_version_historical(self):
        self.plan();w=self.root/'outputs/v410/prior';w.mkdir(parents=True);p=read_json(self.root/'outputs/v430_plans/demo/plan.json');r=read_json(self.root/'outputs/v430_plans/demo/report.json');s=r['plans']['reference']['segments'];ff,fp=v.prev.require_video_tools();rc=v.prev.render(self.media,w/'reference.mp4',s,self.d,.15,ff,fp);write_report(w/'plan.json',{**p,'render_policies':['reference']});write_report(w/'report.json',r);write_report(w/'receipts.json',{'reference':rc});v.prev.manifest(w)
        with patch.object(art.v410,'audit',return_value={}) as a,patch.object(v.prev,'render',side_effect=AssertionError('unexpected encode')):b=self.render(policies=('reference',));a.assert_called_once();self.assertEqual(b['performance']['encoded_count'],0)
        self.assertEqual(rc['summary_sha256'],file_digest(self.root/'outputs/v430/demo/reference.mp4'))
if __name__=='__main__':unittest.main()
