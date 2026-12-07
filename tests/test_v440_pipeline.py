import sys,unittest,tempfile,subprocess,shutil,copy,math
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import studio_v440 as v,semantics_v440 as sem,semantics_v430 as old,perception_v440 as perception,decode_v440 as dec,external_perception_v440 as ext,evaluation_v440 as ev
from actionlens.training_cohort_v160 import write_report,read_json,file_digest,canonical_sha
from test_v420_studio import base,recognition_records
from test_v410_semantic_activity import N,V
from test_v400_intelligence import cells,frames,motion

class Semantics(unittest.TestCase):
    def test_preserves_all_legacy_policies(self):
        b=base();rec=recognition_records(b['rows']);f=frames(20);a,_=old.analyze(b,N,V,.15,rec,f);r,rows=sem.analyze(b,N,V,.15,rec,f)
        for k in v.historical.POLICIES:self.assertEqual(a['plans'][k],r['plans'][k]);self.assertEqual(a['common_reference_metrics'][k],r['common_reference_metrics'][k])
        self.assertEqual(a['recognition_events'],r['recognition_events']);self.assertEqual(a['adaptive_decision'],r['adaptive_decision']);self.assertEqual(r,sem.analyze(b,N,V,.15,rec,f)[0])
    def test_hybrid_budgets(self):
        c=cells();ch,_=sem.consolidate(c,40,N,V)
        for ratio in (.05,.15,.30):
            r=sem.hybrid(c,40,ratio,N,V,ch);self.assertLessEqual(r['selected_seconds'],40*ratio+1e-7);self.assertGreater(r['selected_seconds'],0);self.assertEqual(r,sem.hybrid(c,40,ratio,N,V,ch))
    def test_bridge_weak_gap(self):
        ns={0:{'key':'cup'},1:{'key':'bag'}};vs={0:{'key':'take'},1:{'key':'wash'}};c=[{'start':a,'end':b,'verb_class':0,'noun_class':n,'confidence':s,'motion':0.,'interaction':0.} for a,b,n,s in [(0,4,0,.8),(4,5,1,.2),(5,10,0,.8)]];ch,merges=sem.consolidate(c,10,ns,vs);self.assertEqual(len(ch),1);self.assertEqual(len(merges),1);self.assertEqual(ch[0]['end'],10);c[1]['verb_class']=1;self.assertEqual(len(sem.consolidate(c,10,ns,vs)[0]),3)
    def test_boundary_preserves_labels(self):
        rows=[{'start':0.,'end':2.,'candidate':{'verb_class':0,'noun_class':0,'confidence':.9}},{'start':2.,'end':4.,'candidate':{'verb_class':0,'noun_class':1,'confidence':.9}}];m=[{'time':1.,'residual':.01,'accepted':True},{'time':2.3,'residual':.20,'accepted':True},{'time':3.,'residual':.01,'accepted':True}];out,adj=sem.boundary_candidate(rows,m);self.assertEqual(len(adj),1);self.assertEqual(out[0]['end'],2.2);self.assertEqual(out[0]['end'],out[1]['start']);self.assertEqual([x['candidate'] for x in out],[x['candidate'] for x in rows]);self.assertEqual(rows[0]['end'],2.)
    def test_no_weak_motion_shift(self):
        b=base();out,adj=sem.boundary_candidate(b['rows'],[]);self.assertEqual(out,b['rows']);self.assertFalse(adj)
    def test_open_vocab_box_normalization(self):
        x=ext.boxes({'boxes':[[0,0,100,50],[-1,-1,30,20],[0,0,1,1]],'scores':[.8,.7,.1],'labels':[0,1,0]},['cup','knife'],100,50);self.assertEqual(x[0]['box'],[0,0,1,1]);self.assertEqual(len(x),2)
    def test_open_vocab_nonfinite(self):
        with self.assertRaises(ValueError):ext.boxes({'boxes':[[0,0,float('nan'),2]],'scores':[.8],'labels':[0]},['cup'],10,10)
    def test_asset_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);f=p/'model';f.mkdir();w=f/'model.safetensors';w.write_bytes(b'fixture');m=p/'manifest.json';write_report(m,{'architecture':'owlv2','model_id':'test','revision':'fixture','provenance_url':'fixture','files':{w.name:file_digest(w)}});ext.verify_assets(f,m);w.write_bytes(b'tampered')
            with self.assertRaises(ValueError):ext.verify_assets(f,m)
    def test_contact_import(self):
        s={'schema':'actionlens-contact-v1','source_sha256':'a'*64,'model_id':'fixture','provenance_url':'fixture','checkpoint_sha256':'b'*64,'observations':[{'time':0,'hand_side':'left','state':'portable_object','score':.8}]};r=ext.import_contact(s,'a'*64,[{'time':0}]);self.assertFalse(r['automatic_promotion']);s['observations'].append(s['observations'][0]);
        with self.assertRaises(ValueError):ext.import_contact(s,'a'*64,[{'time':0}])

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class Integration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.media=self.root/'source.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=20','-f','lavfi','-i','sine=frequency=440','-t','20','-c:v','libx264','-c:a','aac',str(self.media)],check=True,timeout=60);self.d=v.prev.probe_video(self.media)['duration_seconds'];self.b=self.root/'outputs/v400/base';self.b.mkdir(parents=True);self.br=base();self.br['duration']=self.d;self.frames=frames(20);self.records=recognition_records(self.br['rows']);write_report(self.b/'plan.json',{'base_job':'old'});write_report(self.b/'report.json',self.br);v.prev.manifest(self.b);self.h=file_digest(self.media);self.mock=patch.object(v.historical,'load_base',return_value=(self.b,self.br,N,V,self.records,self.frames));self.mock.start();self.addCleanup(self.mock.stop)
    def test_plan_no_encode(self):
        with patch.object(v.prev,'render',side_effect=AssertionError('must not encode')):r=v.prepare(self.root,self.media,'base','demo');self.assertEqual(r['status'],'V440_PLAN_REPLAY_PASS');self.assertEqual(len(r['policies']),6);self.assertFalse(list((self.root/'outputs/v440_plans/demo').glob('*.mp4')))
    def test_render_and_reuse(self):
        v.prepare(self.root,self.media,'base','first');v.render(self.root,self.media,'first',('reference',));v.prepare(self.root,self.media,'base','second')
        with patch.object(v.prev,'render',side_effect=AssertionError('must reuse')):r=v.render(self.root,self.media,'second',('reference',));self.assertEqual(r['performance']['encoded_count'],0)
        self.assertEqual(file_digest(self.root/'outputs/v440/first/reference.mp4'),file_digest(self.root/'outputs/v440/second/reference.mp4'));self.assertEqual(self.h,file_digest(self.media))
    def test_edit_plan(self):
        v.prepare(self.root,self.media,'base','demo');p=read_json(self.root/'outputs/v440_plans/demo/plan.json');f=self.root/'edit.json';write_report(f,{'schema':'actionlens-edit-v1','plan_sha256':canonical_sha(p),'segments':[{'start':0,'end':2}]});r=v.edit(self.root,self.media,'demo',f,'edit');self.assertTrue(r['summary_has_audio']);self.assertLessEqual(r['actual_seconds'],3)
    def test_fresh_plan_no_historical_mp4(self):
        # Actual decision/render pipeline, mock only neural perception data.
        key='a'*40;w=self.root/'outputs/v440_perception'/key;w.mkdir(parents=True);write_report(w/'complete.json',{'fixture':True});identity={'duration':20.,'detector':{'mode':'disabled'}};m={'legacy':motion(20),'compensated':motion(20)}
        with patch.object(perception,'prepare',return_value=(key,identity,self.records,m,self.frames,N,V,{'intermediate_mp4_encodes':0})),patch.object(perception,'load',return_value=(identity,self.records,m,self.frames,N,V)),patch.object(perception,'reconstruct',return_value=self.br),patch.object(v.prev,'render',side_effect=AssertionError('must not encode')):
            r=v.prepare(self.root,self.media,None,'fresh');self.assertEqual(r['perception']['intermediate_mp4_encodes'],0);self.assertFalse((self.root/'outputs/v390').exists());self.assertEqual(r['status'],'V440_PLAN_REPLAY_PASS')
    def test_crop_cache_real_decode(self):
        import torch
        ff,_=v.prev.require_video_tools();fn=lambda a,b:dec.tsm.decode_eight_frames(self.media,a,b,width=160,height=96,ffmpeg=ff);folder=self.root/'crops';c=dec.CropCache(folder,{'source':self.h},fn);x=c.get(1.,5.);self.assertEqual(c.misses,1);c2=dec.CropCache(folder,{'source':self.h},lambda *_:self.fail('unexpected decode'));y=c2.get(1.,5.);self.assertTrue(torch.equal(x,y));self.assertTrue(torch.equal(dec.tsm.normalize_rgb_frames(x,torch),dec.tsm.normalize_rgb_frames(y,torch)));self.assertEqual(c2.hits,1);next(folder.glob('*.rgb')).write_bytes(b'bad')
        with self.assertRaises(ValueError):c2.get(1.,5.)
    def test_crop_cap(self):
        import torch
        c=dec.CropCache(self.root/'crops',{},lambda *_:torch.zeros(8,3,224,224,dtype=torch.uint8),limit_bytes=0);c.get(0.,1.);self.assertFalse(list(c.folder.glob('*.rgb')))
    def test_shared_decode_probe(self):
        ff,_=v.prev.require_video_tools();r=dec.probe(self.media,[(1.,5.),(2.,4.),(2.5,3.5)],{'width':160,'height':96},ff);self.assertEqual(len(r['rgb_exact']),3);self.assertEqual(r['rgb_exact'],r['normalized_exact']);self.assertFalse(r['automatic_promotion']);self.assertEqual(file_digest(self.media),self.h)
    def test_real_fresh_perception_resume(self):
        import torch
        from actionlens import custom_video_v390 as custom,epic_tsm_v080 as tsm
        ck=self.root/'checkpoint';ck.write_bytes(b'fixture');model={'checkpoint_sha256':file_digest(ck),'class_hashes':[],'device':'cpu'}
        class Toy(torch.nn.Module):
            def forward(self,x):return torch.arange(397,dtype=x.dtype,device=x.device).reshape(1,-1)
        with patch.object(custom,'native_assets',return_value=(ck,self.root,'cpu',V,N,model)),patch.object(custom,'detection_assets',return_value={'mode':'disabled'}),patch.object(tsm,'safe_checkpoint',return_value={}),patch.object(tsm,'load_official_tsm',return_value=(Toy(),{})):
            key,identity,rec,m,f,nouns,verbs,stats=perception.prepare(self.root,self.media,'cpu',False);self.assertFalse(stats['perception_reused']);self.assertEqual(stats['gray_decodes'],1);self.assertEqual(stats['intermediate_mp4_encodes'],0);self.assertEqual(len(rec),20)
            with patch.object(tsm,'decode_eight_frames',side_effect=AssertionError('must reuse perception')):key2,identity2,rec2,m2,f2,*_,stats2=perception.prepare(self.root,self.media,'cpu',False)
            self.assertEqual((key,identity,rec,m,f),(key2,identity2,rec2,m2,f2));self.assertTrue(stats2['perception_reused']);self.assertEqual(stats2['gray_decodes'],0)
            w=self.root/'outputs/v440_perception'/key;(w/'motion.json').write_text('{}')
            with self.assertRaises(ValueError):perception.prepare(self.root,self.media,'cpu',False)
    def test_quality_comparison(self):
        from actionlens import quality_v440 as quality
        ff,fp=v.prev.require_video_tools();out=quality.comparison(self.media,self.media,ff,fp);self.assertEqual(out['ssim'],1.);self.assertTrue(out['psnr_infinite']);self.assertTrue(out['decoded_audio_hash_equal'])
    def test_blind_review_no_encoding(self):
        from actionlens import review_v440 as review
        v.prepare(self.root,self.media,'base','demo');folder=self.root/'blind';r=review.pack(self.root,self.media,'demo','R01',42,folder);self.assertTrue(r['no_mp4_encoding']);self.assertEqual(r['variants'],6);data=read_json(folder/'review_data.json');self.assertEqual(set(data['variants']),{f'Summary {i}' for i in range(1,7)});self.assertNotIn('hybrid_task',(folder/'review.html').read_text());v.prev.verify(folder);f=self.root/'ratings.json';out=self.root/'rated.json';write_report(f,{'schema':'actionlens-blind-plan-ratings-v1','source_sha256':data['source_sha256'],'plan_sha256':data['plan_sha256'],'ratings':{k:{d:3 for d in ('relevance','completeness','coherence','low_redundancy','audio_continuity')} for k in data['variants']}});self.assertEqual(len(review.collect(folder,f,out)['ratings']),6)
    def test_holdout_fpvsum_plan_without_render(self):
        v.prepare(self.root,self.media,'base','demo');w=self.root/'outputs/v390/old';w.mkdir(parents=True);write_report(w/'plan.json',{'identity':{'model':{'checkpoint_sha256':'a'*64}}});spec=self.root/'spec.json';frozen=self.root/'frozen.json';truth=self.root/'truth.json';out=self.root/'score.json';write_report(spec,{'kind':'fpvsum_intervals','videos':[{'video_id':'demo','job':'demo','media':str(self.media)}]});f=ev.freeze(self.root,spec,frozen);write_report(truth,{'schema':'actionlens-fpvsum-intervals-v1','videos':{'demo':{'source_sha256':self.h,'duration':self.d,'reviewers':{'R1':[{'start':0.,'end':2.}]}}}});r=ev.score(self.root,frozen,f['plan_sha256'],out,truth);self.assertFalse(r['official_score']);self.assertEqual(r['videos'],1);self.assertFalse((self.root/'outputs/v440/demo').exists())
        with self.assertRaises(ValueError):ev.score(self.root,frozen,'bad',self.root/'bad.json',truth)
if __name__=='__main__':unittest.main()
