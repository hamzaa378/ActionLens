import unittest, tempfile, sys, json, zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import validation_v500d as d
from actionlens import advanced_v490 as a
from test_v480_learned import fixture
from actionlens.training_cohort_v160 import write_report,file_digest

def row(vid,anchors,overlap=False,status='AVAILABLE'):
    return dict(video_id=vid,participant_id=vid.split('_')[0],anchors=anchors,train_participant_overlap=overlap,status=status)
class TestValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data,y,g=fixture();cls.data={k:a.prepare(x) for k,x in data.items()};cls.y=y;cls.g=g
        cls.dev={'folds':{k:{'held_out':k,'training':sorted(set(data)-{k}),'predictions':{m:{'labels':y[k].tolist(),'raw_confidence':[.6]*len(y[k])} for m in d.METHODS}} for k in data}}
        cls.model=d.fit_final(cls.data,y,cls.dev);cls.vid=sorted(data)[0];cls.p=d.predict_features(cls.data[cls.vid],cls.model);cls.f={'videos':{cls.vid:{'duration':12,'windows':cls.data[cls.vid]['windows'],'predictions':cls.p}},'summary_plans':{'videos':{cls.vid:d.plans_for(12,cls.p)}}}
    def test_choose(self):self.assertEqual([x['video_id'] for x in d.choose([row('P31_01',200,True),row('P32_01',900),row('P32_02',300),row('P33_01',800),row('P34_01',300)])],['P32_01','P33_01'])
    def test_budget(self):
        with self.assertRaises(ValueError):d.choose([],budget=1801)
    def test_blocked(self):
        with tempfile.TemporaryDirectory() as t:self.assertEqual(d.inventory(Path(t))['status'],'BLOCKED_MISSING_METADATA')
    def test_metadata_only(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a.csv';p.write_text('video_id,participant_id,verb_class\nP31_01,P31,garbage\n');self.assertEqual(d.metadata(p),{'P31_01'})
    def test_exclusions(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/'outputs';p.mkdir();(p/'P32_01_review.json').touch();x=d.project_exclusions(root,{'P31_01':'train'});self.assertTrue({'P01','P31','P32','P21'}<=set(x))
    def test_video_identifier_widths(self):
        for vid in ('P02_1','P02_01','P02_10','P02_100','P02_1000','P02_9999','P02_10000','P02_123456789'):
            self.assertEqual(d.participant(vid),'P02')
        for vid in ('P02_','P2_1000','P002_1','P02_-1','P02_1.0','P02_1a','P02_1000/../x','P02_1000.MP4','P02_１２３４','P02_1000\n'):
            with self.subTest(vid=vid),self.assertRaises(ValueError):d.participant(vid)
    def test_four_digit_metadata_and_exclusion(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);f=p/'train.csv';f.write_text('video_id,participant_id,verb_class\nP02_1000,P02,not-read\nP02_1,P02,not-read\nP02_01,P02,not-read\nP02_1000,P02,not-read\nP03_101,P03,not-read\n');self.assertEqual(d.metadata(f),{'P02_1000','P02_1','P02_01','P03_101'})
            (p/'reports').mkdir();(p/'reports'/'P31_1000_report.json').touch();self.assertIn('P31',d.project_exclusions(p,{}))
            f.write_text('video_id,participant_id\nP02_1000,P03\n')
            with self.assertRaisesRegex(ValueError,'Participant mismatch'):d.metadata(f)
    def test_four_digit_annotation_reader(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'val.csv';header='video_id,participant_id,narration_id,start_timestamp,stop_timestamp,verb,noun,verb_class,noun_class\n';row='P02_1000,P02,n1,00:00:00.000,00:00:01.000,take,cup,1,2\n';f.write_text(header+row+'P03_01,P03,ignored,garbage,garbage,v,n,garbage,garbage\n');a=d.read_validation_actions(f,'P02_1000');self.assertEqual([(x.video_id,x.start,x.end,x.verb_class,x.noun_class) for x in a],[('P02_1000',0.,1.,1,2)])
            for bad in (row.replace('P02,n1','P03,n1'),row.replace(',1,2',',97,2'),row.replace('00:00:01.000','00:00:00.000')):
                f.write_text(header+bad)
                with self.assertRaises(ValueError):d.read_validation_actions(f,'P02_1000')
    def test_metadata_error_location(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'EPIC_100_train.csv'
            p.write_text('video_id,participant_id\nP02_1,P02\nP03_,P03\n')
            with self.assertRaisesRegex(ValueError,r'EPIC_100_train.csv: CSV line 3: Invalid EPIC video identifier'):
                d.metadata(p)
    def test_single_digit_exact_media_lookup(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P31/videos';p.mkdir(parents=True)
            (p/'P31_01.MP4').write_bytes(b'padded')
            self.assertIsNone(d.local_media(root,'P31_1'))
            (p/'P31_1.MP4').write_bytes(b'unpadded')
            self.assertEqual(d.local_media(root,'P31_1'),p/'P31_1.MP4')
            self.assertEqual(d.local_media(root,'P31_01'),p/'P31_01.MP4')
    def test_variable_width_exposure_scan(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);reports=p/'reports';reports.mkdir()
            for name in ('P31_1_report.json','P32_123456_report.json','P123_5_report.json','P2_5_report.json','P33_１２３_report.json'):
                (reports/name).touch()
            excluded=d.project_exclusions(p,{'P34_2':'train'})
            self.assertTrue({'P31','P32','P34'}<=set(excluded));self.assertNotIn('P33',excluded)
    def test_single_digit_annotation_exact_matching(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'val.csv';p.write_text('video_id,participant_id,narration_id,start_timestamp,stop_timestamp,verb,noun,verb_class,noun_class\nP31_1,P31,n1,00:00:00.000,00:00:01.000,take,cup,1,2\nP31_01,P31,n2,00:00:00.000,00:00:01.000,put,cup,2,2\n')
            self.assertEqual([x.narration_id for x in d.read_validation_actions(p,'P31_1')],['n1'])
            self.assertEqual([x.narration_id for x in d.read_validation_actions(p,'P31_01')],['n2'])
    def test_declaration(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(ValueError,'declaration'):d.freeze(Path(t),Path(t)/'run')
    def test_fit_prediction_parity(self):
        m=d.b.factor_fit(self.data,self.y,sorted(self.data));z=d.b.factor_scores(self.data[self.vid],m);ix=self.data[self.vid]['ids'];self.assertEqual(self.p['factorized']['labels'],ix[np.arange(len(z)),z.argmax(1)].tolist())
    def test_prediction_invariant(self):
        self.assertEqual(self.p,d.predict_features(self.data[self.vid],self.model));self.assertEqual(set(self.p),set(d.METHODS))
    def test_bad_model(self):
        with self.assertRaises(ValueError):d.predict_features(self.data[self.vid],{**self.model,'prior':[float('nan')]})
    def test_summary(self):
        x=self.f['summary_plans']['videos'][self.vid];self.assertEqual(set(x['plans']),set(d.SUMMARY))
        for r in x['plans'].values():self.assertAlmostEqual(r['selected_seconds'],1.8)
    def test_scoring(self):
        r=d.evaluate(self.f,{self.vid:self.g[self.vid]});self.assertGreater(r['eligible'],0);self.assertEqual(set(r['aggregate']),set(d.METHODS));self.assertIsNone(r['paired_factorized_reference']['descriptive_cluster_interval_95']);json.dumps(r,allow_nan=False)
    def test_bootstrap(self):
        x={'eligible':10,'factorized':{'correct':7},'reference':{'correct':5}};r=d.bootstrap([x]*3);self.assertAlmostEqual(r['pooled_gain'],.2);self.assertTrue(np.allclose(r['descriptive_cluster_interval_95'],[.2,.2]))
    def test_bundle(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);write_report(p/'inventory.json',{'status':'fixture'});r=d.bundle(p,p/'e.zip');self.assertEqual(r['files'],1)
            with zipfile.ZipFile(p/'e.zip') as z:self.assertIsNone(z.testzip());self.assertIn(file_digest(p/'inventory.json'),z.read('SHA256SUMS.txt').decode())
    def test_blind_review(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);f={**self.f,'videos':{self.vid:{**self.f['videos'][self.vid],'media_sha256':'fixture'}}};write_report(p/'predictions.json',f);r=d.review_pack(p,file_digest(p/'predictions.json'),self.vid,p/'review');self.assertEqual(r['variants'],5);self.assertTrue((p/'review'/'review.html').exists())
    def test_staged_workflow(self):
        # Synthetic media and injectable predictor; no real decoder or GPU.
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);vid='P31_1';train=root/d.ANNOTATION_REL;train.parent.mkdir(parents=True);train.write_text('video_id,participant_id\nP21_01,P21\nP02_1000,P02\nP02_1,P02\n');val=root/d.VAL;val.write_text('video_id,participant_id,narration_id,start_timestamp,stop_timestamp,verb,noun,verb_class,noun_class\n'+''.join(f'{vid},P31,n{i},00:00:{i:02d}.000,00:00:{i+1:02d}.000,v,n,{i%2},0\n' for i in range(12)))
            write_report(root/d.v.third.PLAN,{'all_roles':{k:'additional_train' for k in self.data}});media=root/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P31/videos/P31_1.MP4';media.parent.mkdir(parents=True);media.write_bytes(b'fixture media');ckpt=root/d.CHECKPOINT_REL;ckpt.parent.mkdir(parents=True);ckpt.write_bytes(b'fixture weights');ff=root/'ffmpeg';ff.write_bytes(b'fixture ffmpeg')
            probe={'probe_status':'PROBED_UNVERIFIED','duration_seconds':12,'video_stream_count':1,'width':640,'height':360};pp=root/'inventory.json';job=root/'job';q=[0.]*397;q[0]=.6;q[1]=.4;q[97]=1.
            with patch.object(d,'probe_video',return_value=probe),patch.object(d.shutil,'which',return_value=str(ff)),patch.object(d.v.cache,'EXPECTED_CHECKPOINT',file_digest(ckpt)),patch.object(d,'frozen_dev',return_value=self.dev),patch.object(a,'load',return_value=(self.data,self.y,self.g,{'media_hashes':{}},{})),patch.object(d.native,'require_video_tools',return_value=(str(ff),str(ff))),patch.object(d.native,'native_assets',return_value=(ckpt,root,'cuda')),patch.object(d.native,'native_predict',return_value=lambda x,y:q):
                inv=d.inventory(root);self.assertEqual(inv['status'],'PREFLIGHT_READY');self.assertEqual(inv['selected'][0]['video_id'],vid);write_report(pp,inv)
                with self.assertRaisesRegex(ValueError,'SHA required'):d.freeze(root,job,True,1,1800,pp,'wrong')
                r=d.freeze(root,job,True,1,1800,pp,file_digest(pp));sha=r['protocol_sha256'];self.assertFalse(r['independent_test'])
                with self.assertRaisesRegex(ValueError,'not authorized|explicit'):d.infer(root,job,sha)
                r=d.infer(root,job,sha,True);self.assertGreater(r['new_clip_calls'],0);self.assertLessEqual(r['new_clip_calls'],36);predsha=r['predictions_sha256'];(job/'predictions.json').unlink();r=d.infer(root,job,sha);self.assertEqual(r['new_clip_calls'],0)
                with self.assertRaisesRegex(ValueError,'hash mismatch'):d.score(root,job,sha,'wrong')
                result=d.score(root,job,sha,r['predictions_sha256']);self.assertGreater(result['eligible'],0);self.assertFalse(result['independent_test']);self.assertTrue((job/'score.json').is_file())
if __name__=='__main__':unittest.main()
