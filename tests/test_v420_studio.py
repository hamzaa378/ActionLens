import sys,unittest,tempfile,copy,shutil,subprocess,json,importlib.util
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import studio_v420 as v, recognition_v420 as rec, domain_models_v420 as models,evaluation_v420 as ev
from actionlens.training_cohort_v160 import write_report,file_digest
from test_v400_intelligence import rows,frames,motion
from test_v410_semantic_activity import N,V

def base(n=20):
    r=v.prev.analyze(rows(n),frames(n),motion(n),n,N,.15,[{'start':0,'end':3}]);r.update(duration=n,detector_enabled=False);r['plans']['reference']['segments'][0]['confidence']=.8;return r

def metric(c=.8,e=10,p=10,r=10):return {'mean_confidence':c,'predicted_events_half_covered':e,'distinct_pairs':p,'continuous_runs':r,'covered_quarters':4,'unused_seconds':0.}

def prediction(v,n):
    p=[0.]*397;p[v]=1.;p[97+n]=1.;return [p,p,p]

def recognition_records(rr):return [{'interval':r['window'],'probabilities':prediction(r['reference']['verb_class'],r['reference']['noun_class'])} for r in rr]

def contact_sample(pid,role,x,yes):return {'participant':pid,'split':role,'hand':[[x,.4]]*21,'box':[.3,.3,.5,.5],'score':.8,'contact':yes}

class TestV420(unittest.TestCase):
    def test_adaptive(self):self.assertEqual(v.choose({'reference':metric(),'event_coverage':metric(r=8),'task_aware':metric(e=11,r=7)})['selected'],'task_aware')
    def test_confidence_guard(self):self.assertEqual(v.choose({'reference':metric(),'event_coverage':metric(c=.7,r=8),'task_aware':metric(c=.7,r=7)})['selected'],'reference')
    def test_coverage_guard(self):self.assertEqual(v.choose({'reference':metric(),'event_coverage':metric(e=9,r=8),'task_aware':metric(p=9,r=7)})['selected'],'reference')
    def test_no_change_on_confident(self):
        rr=rows(8);a,c=rec.rerank(recognition_records(rr),rr,N,[]);self.assertFalse(c);self.assertEqual([rec.pair(x['candidate']) for x in a],[rec.pair(x['reference']) for x in rr])
    def test_grid_mismatch(self):
        rr=rows(8);rr[0]['window']=[1,2];records=recognition_records(rr);records[0]['interval']=[0,1]
        with self.assertRaises(ValueError):rec.rerank(records,rr,N,[])
    def test_features(self):self.assertEqual(len(rec.interaction_features([[.4,.4]]*21,[.3,.3,.5,.5],.8)),12)
    def test_bad_box(self):
        with self.assertRaises(ValueError):rec.interaction_features([[.4,.4]]*21,[.5,.3,.3,.5],.8)
    def test_compatibility(self):
        from types import SimpleNamespace
        p=rec.fit_compatibility([SimpleNamespace(verb_class=1,noun_class=2)]);self.assertEqual(rec.compatibility(p,1,2),1.);self.assertEqual(rec.compatibility(p,1,3),0.)
    def test_partition(self):
        s={'schema':'actionlens-interaction-v1','records':[contact_sample('a','train',.1,False),contact_sample('a','train',.4,True),contact_sample('b','validation',.2,False),contact_sample('b','validation',.45,True)]};self.assertEqual(len(models.dataset(s,ROOT,'interaction')[1]['train']),2);s['records'][2]['participant']='a'
        with self.assertRaises(ValueError):models.dataset(s,ROOT,'interaction')
    def test_duplicate_geometry(self):
        s={'schema':'actionlens-interaction-v1','records':[contact_sample('a','train',.1,False),contact_sample('b','validation',.1,False)]}
        with self.assertRaises(ValueError):models.dataset(s,ROOT,'interaction')
    def test_detection_counts(self):
        b={'label':'cup','box':[0,0,1,1],'score':.9};self.assertEqual(models.counts([b,b],[b]),(1,1,0))
    def test_analysis(self):
        a=v.analyze(base(),N,V,.15);self.assertEqual(set(a['plans']),set(v.POLICIES));self.assertEqual(a['plans']['adaptive'],a['plans'][a['adaptive_decision']['selected']]);self.assertEqual(a,v.analyze(base(),N,V,.15))
    def test_ratios(self):
        for ratio in (.05,.1,.3):
            a=v.analyze(base(),N,V,ratio);self.assertTrue(all(m['selected_seconds']<=20*ratio+1e-7 for m in a['common_reference_metrics'].values()))
    def test_metadata_ids(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.csv';p.write_text('video_id,label\nP01_01,1\nP01_01,2\nP02_01,3\n');self.assertEqual(ev.metadata_ids(p),{'P01_01','P02_01'})
    def test_eval_wrong_plan(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'p.json';write_report(p,{'kind':'fpvsum_intervals'});
            with self.assertRaises(ValueError):ev.score(Path(td),p,'bad',Path(td)/'out.json')
    def test_unreviewed_object_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);im=p/'image.png';im.write_bytes(b'fake');s={'schema':'actionlens-objects-v1','classes':['cup'],'records':[{'participant':'P01','split':'train','image':'image.png','sha256':file_digest(im),'reviewed':False,'objects':[]}]}
            with self.assertRaises(ValueError):models.dataset(s,p,'objects')
    def test_object_path_escape(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);s={'schema':'actionlens-objects-v1','classes':['cup'],'records':[{'participant':'P01','split':'train','image':'../image.png','sha256':'bad','reviewed':True,'objects':[]}]}
            with self.assertRaises(ValueError):models.dataset(s,p,'objects')
    def test_fpvsum_freeze_and_score(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);media=root/'video.mp4';media.write_bytes(b'video');w=root/'outputs/v420/job';w.mkdir(parents=True);b=root/'outputs/v400/base';b.mkdir(parents=True);o=root/'outputs/v390/old';o.mkdir(parents=True);write_report(b/'plan.json',{'base_job':'old'});write_report(o/'plan.json',{'identity':{'model':{'checkpoint_sha256':'test'}}});write_report(w/'plan.json',{'base_job':'base','ratio':.15});seg=[{'start':0,'end':3}];write_report(w/'report.json',{'duration':20,'plans':{'adaptive':{'segments':seg}},'reference_events':[],'recognition_events':[]});v.prev.manifest(w);sp=root/'spec.json';write_report(sp,{'kind':'fpvsum_intervals','videos':[{'video_id':'video','media':str(media),'job':'job'}]});pl=root/'frozen.json'
            with patch.object(v,'audit',return_value={}):f=ev.freeze(root,sp,pl)
            truth=root/'truth.json';write_report(truth,{'schema':'actionlens-fpvsum-intervals-v1','videos':{'video':{'source_sha256':file_digest(media),'duration':20,'reviewers':{'A':seg,'B':[{'start':3,'end':6}]}}}});r=ev.score(root,pl,f['plan_sha256'],root/'result.json',truth);self.assertEqual(r['per_video']['video']['mean_f1'],.5);self.assertFalse(r['official_score'])
    def test_train_score_rejects_fitted_prior(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);w=root/'outputs/v420/job';w.mkdir(parents=True);write_report(w/'plan.json',{'experimental_models':{},'training_prior_sha256':'not-null'});write_report(w/'report.json',{})
            with patch.object(v,'audit',return_value={}):
                with self.assertRaises(ValueError):ev.score_train_job(root,root/'P30_101.MP4','job',root/'out.json')
    @unittest.skipUnless(importlib.util.find_spec('torch'),'torch unavailable')
    def test_contact_training(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);s=p/'s.json';write_report(s,{'schema':'actionlens-interaction-v1','records':[contact_sample('a','train',.1,False),contact_sample('a','train',.4,True),contact_sample('b','validation',.2,False),contact_sample('b','validation',.45,True)]});r=models.train(s,p/'model','interaction',epochs=1,authorize=True);self.assertEqual(r['train_count'],2);self.assertFalse(r['automatic_promotion']);net,meta=models.load(p/'model','interaction');self.assertEqual(net(torch.zeros(1,12)).shape,(1,1));(p/'model/weights.pt').write_bytes(b'bad')
            with self.assertRaises(ValueError):models.load(p/'model','interaction')
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_build_and_edit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);media=root/'source.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=20','-f','lavfi','-i','sine=frequency=440','-t','20','-c:v','libx264','-c:a','aac',str(media)],check=True,timeout=60);d=v.prev.probe_video(media)['duration_seconds'];b=root/'outputs/v400/base';b.mkdir(parents=True);older=root/'outputs/v390/old';older.mkdir(parents=True);write_report(older/'plan.json',{'identity':{}});r=base();r['duration']=d;write_report(older/'recognition_cache.json',{'records':recognition_records(r['rows'])});write_report(b/'report.json',r);write_report(b/'plan.json',{'base_job':'old'});v.prev.manifest(b);h=file_digest(media)
            with patch.object(v.prev,'audit',return_value={}),patch.object(v.prev,'vocabulary',return_value=(V,N)):
                a=v.build(root,media,'base','out',.15,('reference','adaptive'));self.assertEqual(v.audit(root,media,'out'),a);w=root/'outputs/v420/out';p=v.read_json(w/'plan.json');f=root/'edit.json';write_report(f,{'schema':'actionlens-edit-v1','plan_sha256':v.canonical_sha(p),'segments':[{'start':0,'end':2}]});self.assertTrue(v.edit(root,media,'out',f,'edit')['summary_has_audio']);self.assertEqual(file_digest(media),h);(w/'review.html').write_text('tampered')
                with self.assertRaises(ValueError):v.audit(root,media,'out')
if __name__=='__main__':unittest.main()
