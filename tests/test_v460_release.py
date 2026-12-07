import sys,unittest,tempfile,subprocess,shutil,copy
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import guarded_decode_v460 as g,studio_v460 as v,export_v460 as exp,objects_v460 as obj,fusion_v460 as fusion,perception_v460 as perception
from actionlens.training_cohort_v160 import write_report,read_json,file_digest,canonical_sha
from test_v420_studio import base,recognition_records,prediction
from test_v410_semantic_activity import N,V
from test_v400_intelligence import frames,motion
import torch

class Unit(unittest.TestCase):
    def test_fusion_preserves_reference_and_grid(self):
        rec=[{'interval':list(x),'probabilities':prediction(j//4%5,3)} for j,x in enumerate(g.custom.cache.grid(20.,1.))];rows=fusion.dense.dense_rows(rec,20.,motion(20));n={i:{'key':str(i)} for i in range(300)};out,changes,support=fusion.refine(rows,rec,n);self.assertEqual([x['reference'] for x in rows],[x['reference'] for x in out]);self.assertEqual([(x['start'],x['end']) for x in rows],[(x['start'],x['end']) for x in out]);self.assertEqual((out,changes,support),fusion.refine(rows,rec,n));self.assertTrue(all(a['candidate']['confidence']>=.85*b['reference']['confidence']-1e-9 for a,b in zip(out,rows)))
    def test_object_valid(self):obj.validate_row({'time':1,'image_sha256':'a'*64,'objects':[{'label':'cup','score':.8,'box':[0,0,.5,.5]}]},1)
    def test_object_bad_box(self):
        with self.assertRaises(ValueError):obj.validate_row({'time':1,'image_sha256':'a'*64,'objects':[{'label':'cup','score':.8,'box':[0,0,2,.5]}]},1)
    def test_object_bad_time(self):
        with self.assertRaises(ValueError):obj.validate_row({'time':1,'image_sha256':'a'*64,'objects':[]},2)
    def test_bootstrap(self):
        from actionlens import statistics_v460 as stat
        rows={f'P{i}_01':{'eligible':10,'correct':{'reference':5,'candidate':6},'sequence':{'correct':5},'temporal_only':{'correct':4}} for i in (1,2)};r=stat.bootstrap(rows,100);self.assertEqual(r['variants']['candidate']['delta_pp'],10);self.assertEqual(r['variants']['candidate']['percentile_95_interval_pp'],[10,10]);self.assertEqual(r,stat.bootstrap(rows,100))
    def test_grid_tail(self):
        for group in g.windows(20.2):self.assertEqual(len(group),len(set(group)));self.assertTrue(all(a<b and b<=20.2+1e-8 for a,b in group))
    def test_reject_wrong_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad';p.write_text('{}');
            with self.assertRaises(ValueError):g.Guarded(p,{},'ff',p,'bad')

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class Integration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.media=self.root/'source.mp4';self.ff,self.fp=v.prev.require_video_tools();subprocess.run([self.ff,'-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=25','-f','lavfi','-i','sine=frequency=440','-t','20','-c:v','libx264','-c:a','aac',str(self.media)],check=True,timeout=60);self.meta=v.prev.probe_video(self.media,self.fp);self.cert=self.root/'cert.json';self.b=self.root/'outputs/v400/base';self.b.mkdir(parents=True);self.br=base();self.br['duration']=self.meta['duration_seconds'];self.frames=frames(20);self.records=recognition_records(self.br['rows']);write_report(self.b/'plan.json',{'base_job':'old'});write_report(self.b/'report.json',self.br);v.prev.manifest(self.b);self.h=file_digest(self.media);self.mock=patch.object(v.historical,'load_base',return_value=(self.b,self.br,N,V,self.records,self.frames));self.mock.start();self.addCleanup(self.mock.stop)
    def test_certificate_resume_and_guard(self):
        r=g.certificate(self.media,self.meta,self.ff,self.cert,2);self.assertEqual(r['completed_groups'],2);self.assertFalse(r['complete']);r=g.certificate(self.media,self.meta,self.ff,self.cert,3);self.assertEqual(r['completed_groups'],3)
        with patch.object(g,'legacy',side_effect=AssertionError('must not recertify')):self.assertEqual(r,g.certificate(self.media,self.meta,self.ff,self.cert,3))
        a=g.Guarded(self.media,self.meta,self.ff,self.cert,file_digest(self.cert));group=g.windows(self.meta['duration_seconds'])[0];expected=[g.legacy(self.media,self.meta,self.ff,*w) for w in group];self.assertTrue(all(torch.equal(x,a.get(*w)) for w,x in zip(group,expected)));self.assertEqual(a.shared_count+a.fallback_count,len(group));self.assertEqual(self.h,file_digest(self.media))
    def test_guard_wrong_pixels_fallback(self):
        g.certificate(self.media,self.meta,self.ff,self.cert,1);a=g.Guarded(self.media,self.meta,self.ff,self.cert,file_digest(self.cert));w=g.windows(self.meta['duration_seconds'])[0][0];x=g.legacy(self.media,self.meta,self.ff,*w)
        with patch.object(g,'shared',return_value=[torch.bitwise_xor(g.legacy(self.media,self.meta,self.ff,*z),255) for z in g.windows(self.meta['duration_seconds'])[0]]):self.assertTrue(torch.equal(a.get(*w),x));self.assertEqual(a.fallback_count,1)
    def test_certificate_tamper(self):
        g.certificate(self.media,self.meta,self.ff,self.cert,1);x=read_json(self.cert);x['rows'][0]['legacy_sha256'][0]='a'*64;write_report(self.cert,x)
        with self.assertRaises(ValueError):g.Guarded(self.media,self.meta,self.ff,self.cert,file_digest(self.cert))
    def test_plan_preserves_six_and_search(self):
        with patch.object(v.prev,'render',side_effect=AssertionError('must not encode')):r=v.prepare(self.root,self.media,'base','demo');self.assertEqual(r['status'],'V460_PLAN_REPLAY_PASS')
        _,p,x,_=v.audit_plan(self.root,self.media,'demo');old=v.sem.analyze(self.br,N,V,.15,self.records,self.frames)[0];self.assertEqual(x['plans'],old['plans']);self.assertEqual(x['recognition_events'],old['recognition_events']);self.assertTrue(x['search_events']);self.assertIn('actionSearch',(self.root/'outputs/v460_plans/demo/review.html').read_text())
    def test_export_fallback_actual_software(self):
        v.prepare(self.root,self.media,'base','demo')
        with patch.object(exp.hw,'preflight',return_value={'returncode':1}),patch.object(exp.q,'hardware_candidate',side_effect=AssertionError('must skip')):r=exp.export(self.root,self.media,'demo','reference','export',hardware=True)
        self.assertEqual(r['actual_encoder'],'libx264');self.assertEqual(r['fallback_reason'],'NVENC preflight unavailable');v.prev.verify(self.root/'outputs/v460_exports/export');self.assertEqual(self.h,file_digest(self.media));self.assertLessEqual(r['validation']['probe']['duration_seconds'],3.)
    def test_object_runner_resume_mock_model(self):
        import types
        v.prepare(self.root,self.media,'base','demo');bundle=self.root/'bundle';folder=bundle/'model';folder.mkdir(parents=True);w=folder/'model.safetensors';w.write_bytes(b'fixture');asset={'architecture':'owlv2','model_id':obj.pinned.MODEL,'revision':obj.pinned.REV,'provenance_url':'fixture','files':{w.name:file_digest(w)}};write_report(bundle/'manifest.json',asset)
        class Processor:
            @classmethod
            def from_pretrained(cls,*a,**kw):return cls()
            def __call__(self,**kw):return {'pixels':torch.zeros(1)}
            def post_process_grounded_object_detection(self,**kw):return [{'boxes':torch.tensor([[0,0,30,30]]),'scores':torch.tensor([.8]),'labels':torch.tensor([0])}]
        class Model(torch.nn.Module):
            @classmethod
            def from_pretrained(cls,*a,**kw):return cls()
            def forward(self,**kw):return None
        fake=types.ModuleType('transformers');fake.__version__='fixture';fake.Owlv2Processor=Processor;fake.Owlv2ForObjectDetection=Model
        with patch.dict(sys.modules,{'transformers':fake}),patch.object(obj.pinned,'WEIGHT_SHA',file_digest(w)):
            r=obj.run(self.root,self.media,'demo',bundle,'objects','v460','cpu',1,3);self.assertEqual(r['frames'],3);self.assertEqual(r['detections'],3)
            with patch.object(Model,'from_pretrained',side_effect=AssertionError('must not reload')):self.assertEqual(r,obj.run(self.root,self.media,'demo',bundle,'objects','v460','cpu',1,3))
            path=self.root/'outputs/v460_objects/objects/report.json';rr=fusion.run(self.root,self.media,'demo','v460',path,file_digest(path),self.root/'fusion.json');self.assertIn('owl_fusion',rr['variants']);self.assertFalse(rr['automatic_promotion'])
    def test_score_training_fixture(self):
        from actionlens.epic_actions import Action
        from actionlens.training_cohort_v160 import ANNOTATION_REL
        v.prepare(self.root,self.media,'base','demo');fr=self.root/'fusion.json';fusion.run(self.root,self.media,'demo','v460',None,None,fr)
        w=self.root/'reports/v450/experiment';w.mkdir(parents=True);ann=self.root/ANNOTATION_REL;ann.parent.mkdir(parents=True);ann.write_text('fixture');write_report(w/'plan.json',{'media_hashes':{'SOURCE':file_digest(self.media)},'annotation_sha256':file_digest(ann)});v.prev.manifest(w)
        with patch('actionlens.epic_actions.read_actions',return_value=[Action('SOURCE','a',0.,20.,'wash','cup',0,3)]):r=fusion.score_training(self.root,self.media,fr,file_digest(fr),self.root/'score.json')
        self.assertEqual(r['eligible'],20);self.assertIn('reference',r['variants']);self.assertFalse(r['independent_test'])
    def test_fresh_guarded_perception(self):
        ck=self.root/'checkpoint';ck.write_bytes(b'fixture');model={'checkpoint_sha256':file_digest(ck),'class_hashes':[],'device':'cpu'};g.certificate(self.media,self.meta,self.ff,self.cert,2)
        class Toy(torch.nn.Module):
            def forward(self,x):return torch.arange(397,dtype=x.dtype,device=x.device).reshape(1,-1)
        with patch.object(g.custom,'native_assets',return_value=(ck,self.root,'cpu',V,N,model)),patch.object(g.custom,'detection_assets',return_value={'mode':'disabled'}),patch.object(perception.tsm,'safe_checkpoint',return_value={}),patch.object(perception.tsm,'load_official_tsm',return_value=(Toy(),{})):
            key,identity,rec,m,f,nouns,verbs,stats=perception.prepare(self.root,self.media,'cpu',False,self.cert,file_digest(self.cert));self.assertEqual(len(rec),20);self.assertGreater(stats['guarded_shared'],0);self.assertGreater(stats['guarded_fallback'],0);self.assertEqual(stats['intermediate_mp4_encodes'],0)
            with patch.object(g,'legacy',side_effect=AssertionError('must reuse')):self.assertTrue(perception.prepare(self.root,self.media,'cpu',False,self.cert,file_digest(self.cert))[-1]['perception_reused'])
        self.assertFalse((self.root/'outputs/v390').exists())
if __name__=='__main__':unittest.main()
