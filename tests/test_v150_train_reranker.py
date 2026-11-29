"""V0.15 regression: train/dev leakage safeguards, ranking, reproducibility, honest claims."""
import copy
import json
import math
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from test_v110_performance_statistics import fixture
from actionlens.epic_actions import Action
from actionlens.trainable_reranker_v150 import (
 PROTOCOL,FEATURES,TrainingProtocolError,validate_protocol,validate_report,
 make_examples,candidate_features,train_reranker,decode,decoded_events,
 evaluate_development,summarize_by_participant,score_candidates,report_fingerprint,
 correctness_features,correctness_samples,fit_correctness_calibrator,calibrated_correctness,calibration_metrics)
from actionlens.epic_tsm_v080 import sha256_file
import learned_reranker_v150 as runner

CK='b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c'

def sample(vid='P02_01'):
    r=fixture();r['model']['checkpoint_sha256']=CK
    for w in r['raw_windows']:
        w['video_id']=vid
        w['verb_class']=0;w['noun_class']=0;w['confidence']=.55
        w['top5']=[{'verb_class':a,'noun_class':b,'confidence':c} for a,b,c in (
             (0,0,.55),(1,1,.20),(2,2,.1),(3,3,.06),(4,4,.04))]
    for e in r['event_predictions']:
        e.update(video_id=vid,verb_class=0,noun_class=0,confidence=.55)
    return r

def gt(vid='P02_01'):
    return [Action(vid,vid+'_n1',0.,20.,'take','plate',0,0)]

def make_protocol():
    return {'protocol':PROTOCOL,'annotations':'EPIC_100_train.csv','checkpoint_sha256':CK,
            'frozen_before_annotations':True,'automatic_promotion':False,
            'train':[{'video_id':f'P{i:02d}_01','participant_id':f'P{i:02d}','prediction_sha256':'a'*64} for i in (2,3,4)],
            'development':[{'video_id':f'P{i:02d}_01','participant_id':f'P{i:02d}','prediction_sha256':'b'*64} for i in (5,6)]}

class ProtocolTests(unittest.TestCase):
    def test_01_valid(self):self.assertEqual(len(validate_protocol(make_protocol())['train']),3)
    def test_02_bad_protocol(self):
        p=make_protocol();p['protocol']='OTHER'
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_03_validation_split_forbidden(self):
        p=make_protocol();p['annotations']='EPIC_100_validation.csv'
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_04_P01_11_forbidden(self):
        p=make_protocol();p['train'][0]['video_id']='P01_11';p['train'][0]['participant_id']='P01'
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_05_requires_three_train_groups(self):
        p=make_protocol();p['train']=p['train'][:2]
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_06_requires_two_dev_groups(self):
        p=make_protocol();p['development']=p['development'][:1]
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_07_participant_leakage(self):
        p=make_protocol();p['development'][0]['video_id']='P02_99';p['development'][0]['participant_id']='P02'
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_08_duplicate_video(self):
        p=make_protocol();p['train'].append(p['train'][0])
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_09_no_hash(self):
        p=make_protocol();p['train'][0]['prediction_sha256']='123'
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_10_no_auto_promotion(self):
        p=make_protocol();p['automatic_promotion']=True
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_11_unfrozen_rejected(self):
        p=make_protocol();p['frozen_before_annotations']=False
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_12a_P01_other_video_participant_forbidden(self):
        p=make_protocol();p['train'][0]['video_id']='P01_01';p['train'][0]['participant_id']='P01'
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)
    def test_12_unsafe_video(self):
        p=make_protocol();p['train'][0]['video_id']='../../bad'
        with self.assertRaises(TrainingProtocolError):validate_protocol(p)

class DataAndModelTests(unittest.TestCase):
    def test_13_report_valid(self):self.assertEqual(len(validate_report(sample(),'P02_01',CK)),10)
    def test_14_checkpoint_mismatch(self):
        with self.assertRaises(TrainingProtocolError):validate_report(sample(),'P02_01','a'*64)
    def test_15_no_partial_report(self):
        r=sample();r['model']['full_video_processed']=False
        with self.assertRaises(ValueError):validate_report(r,'P02_01')
    def test_16_gt_alignment(self):
        ex,stats=make_examples(sample(),gt(),'P02_01')
        self.assertEqual(stats['eligible'],10);self.assertEqual(stats['top5_recoverable'],10)
        self.assertEqual(len(ex),10)
    def test_17_missing_top5_gt(self):
        actual=[Action('P02_01','n',0,20,'outside','outside',81,91)]
        ex,stats=make_examples(sample(),actual,'P02_01')
        self.assertEqual(len(ex),0);self.assertEqual(stats['outside_top5'],10)
    def test_18_unannotated(self):
        ex,s=make_examples(sample(),[],'P02_01')
        self.assertEqual(s['unannotated'],10);self.assertFalse(ex)
    def test_19_features_valid(self):
        fs=candidate_features(sample()['raw_windows'],1)
        self.assertEqual(len(fs),5);self.assertEqual(len(fs[0]),len(FEATURES))
        self.assertTrue(all(math.isfinite(x) for row in fs for x in row))
    def test_20_feature_determinism(self):
        r=sample()['raw_windows'];self.assertEqual(candidate_features(r,4),candidate_features(r,4))
    def test_21_train_requires_samples(self):
        with self.assertRaises(TrainingProtocolError):train_reranker([])
    def test_22_train_reproducible(self):
        ex,_=make_examples(sample(),gt(),'P02_01')
        w1,info1=train_reranker(ex*2);w2,info2=train_reranker(ex*2)
        self.assertEqual(w1,w2);self.assertEqual(info1,info2)
    def test_23_softmax_score_ranking(self):
        fs=candidate_features(sample()['raw_windows'],4)
        self.assertEqual(len(score_candidates(fs,[1.,0.,0.,0.,0.,0.,0.,0.,0.])),5)
    def test_24_invalid_weights(self):
        with self.assertRaises(TrainingProtocolError):score_candidates([[1.]], [float('nan')]*9)
    def test_25_annotations_not_read_at_decode(self):
        report=sample();prior=[1.,.45,.07,0,0,0,0,0,0]
        with patch.object(runner,'read_actions',side_effect=AssertionError('dev annotation read')):
            self.assertEqual(len(decode(report,prior)['windows']),10)
    def test_26_decode_top5_only(self):
        r=sample();d=decode(r,[1.,.45,.07,0,0,0,0,0,0])
        for row,p in zip(r['raw_windows'],d['windows']):
            self.assertIn((p['verb_class'],p['noun_class']),[(q['verb_class'],q['noun_class']) for q in row['top5']])
    def test_27_no_original_mutation(self):
        r=sample();clone=copy.deepcopy(r);decode(r,[1.,.45,.07,0,0,0,0,0,0]);self.assertEqual(r,clone)
    def test_28_valid_decoded_events(self):
        r=sample();d=decode(r,[1.,.45,.07,0,0,0,0,0,0]);self.assertTrue(decoded_events(r,d))
    def test_29_eligible_evaluation(self):
        r=sample();d=decode(r,[1.,.45,.07,0,0,0,0,0,0]);e=evaluate_development(r,gt(),d)
        self.assertEqual(e['eligible'],10)
        self.assertEqual(e['candidate_pair_agreement'],1.)
    def test_30_no_fake_ci(self):
        p={'participant_id':'P02','baseline_pair_agreement':.4,'candidate_pair_agreement':.5,
           'delta_pair_agreement':.1,'baseline_internal_map':.4,'candidate_internal_map':.3,'delta_internal_map':-.1}
        x=summarize_by_participant([p]);self.assertIsNone(x['confidence_interval']);self.assertFalse(x['promoted_to_production'])
    def test_31_fingerprint_stable(self):self.assertEqual(report_fingerprint(make_protocol()),report_fingerprint(make_protocol()))

class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.ann=self.root/'datasets/epic_kitchens/annotations_source/EPIC_100_train.csv'
        self.ann.parent.mkdir(parents=True)
        self.ann.write_text('video_id,narration_id,start_timestamp,stop_timestamp,verb,noun,verb_class,noun_class\n',encoding='utf8')
        self.protocol=make_protocol();self.manifest=self.root/'protocol.json'
        ck=self.root/'weights/epic100/tsm_rgb.ckpt';ck.parent.mkdir(parents=True);ck.write_bytes(b'fake test checkpoint')
        self.protocol['checkpoint_sha256']=sha256_file(ck)
        for split in ('train','development'):
            for row in self.protocol[split]:
                fp=self.root/f'outputs/v080_epic_tsm/{row["video_id"]}_tsm_windows.json'
                fp.parent.mkdir(parents=True,exist_ok=True)
                rep=sample(row['video_id']);rep['model']['checkpoint_sha256']=self.protocol['checkpoint_sha256']
                if split=='train':
                    for idx,w in enumerate(rep['raw_windows']):
                        if idx%4==0:
                            w['verb_class']=1;w['noun_class']=1
                            w['top5'][0]={'verb_class':1,'noun_class':1,'confidence':.55}
                            w['top5'][1]={'verb_class':0,'noun_class':0,'confidence':.20}
                            rep['event_predictions'][idx].update(verb_class=1,noun_class=1)
                fp.write_text(json.dumps(rep),encoding='utf8')
                row['prediction_sha256']=sha256_file(fp)
                with self.ann.open('a',encoding='utf8') as f:
                    f.write(f'{row["video_id"]},{row["video_id"]}_1,00:00:00.000,00:00:20.000,take,plate,0,0\n')
        self.manifest.write_text(json.dumps(self.protocol),encoding='utf8')
    def test_32_scan_no_annotation_access(self):
        with patch.object(runner,'read_actions',side_effect=AssertionError('leaked')):
            self.assertEqual(len(runner.scan(self.root)['valid_training_eligible_reports']),5)
    def test_33_end_to_end_train_dev_audit(self):
        tr=runner.run_train(self.root,self.manifest)
        self.assertTrue(Path(tr['weights_file']).exists())
        d=runner.run_development(self.root,self.manifest)
        self.assertEqual(d['participant_groups'],2)
        a=runner.run_audit(self.root,self.manifest)
        self.assertTrue(a['development_present'])
    def test_34_no_overwrite(self):
        runner.run_train(self.root,self.manifest)
        with self.assertRaises(TrainingProtocolError):runner.run_train(self.root,self.manifest)
    def test_35_dev_requires_model(self):
        with self.assertRaises(TrainingProtocolError):runner.run_development(self.root,self.manifest)
    def test_36_hash_rejects_modified_prediction(self):
        item=self.protocol['train'][0]
        fp=self.root/f'outputs/v080_epic_tsm/{item["video_id"]}_tsm_windows.json'
        fp.write_text(fp.read_text()+' ',encoding='utf8')
        with self.assertRaises(TrainingProtocolError):runner.run_train(self.root,self.manifest)
    def test_37_annotation_split_guard(self):
        self.protocol['annotations']='EPIC_100_validation.csv';self.manifest.write_text(json.dumps(self.protocol))
        with self.assertRaises(TrainingProtocolError):runner.run_train(self.root,self.manifest)
    def test_38_tampered_weights_audit_fails(self):
        tr=runner.run_train(self.root,self.manifest);p=Path(tr['weights_file']);d=json.loads(p.read_text())
        d['feature_weights'][0]+=1;p.write_text(json.dumps(d))
        with self.assertRaises(TrainingProtocolError):runner.run_audit(self.root,self.manifest)
    def test_39_no_silent_re_evaluate(self):
        runner.run_train(self.root,self.manifest);runner.run_development(self.root,self.manifest)
        with self.assertRaises(TrainingProtocolError):runner.run_development(self.root,self.manifest)
    def test_40a_training_reads_only_training_labels(self):
        real=runner.read_actions;read_ids=[]
        def traced(path,video_id=None):
            read_ids.append(video_id);return real(path,video_id)
        with patch.object(runner,'read_actions',side_effect=traced):
            runner.run_train(self.root,self.manifest)
        self.assertEqual(set(read_ids),{r['video_id'] for r in self.protocol['train']})
    def test_40_tampered_dev_audit_fails(self):
        runner.run_train(self.root,self.manifest);d=runner.run_development(self.root,self.manifest)
        p=Path(d['report']);x=json.loads(p.read_text());x['grouped_results']['mean_delta_internal_map']=.999;p.write_text(json.dumps(x))
        with self.assertRaises(TrainingProtocolError):runner.run_audit(self.root,self.manifest)

class CalibrationTests(unittest.TestCase):
    def test_41_features_dimension(self):
        r=sample();self.assertEqual(len(correctness_features(r['raw_windows'],0)),5)
    def test_42_training_has_positive_negative(self):
        r=sample();r['raw_windows'][0]['verb_class']=1;r['raw_windows'][0]['noun_class']=1
        r['raw_windows'][0]['top5'][0]['verb_class']=1;r['raw_windows'][0]['top5'][0]['noun_class']=1
        r['raw_windows'][0]['top5'][1]['verb_class']=0;r['raw_windows'][0]['top5'][1]['noun_class']=0
        e=correctness_samples(r,gt(),'P02_01')
        self.assertEqual({q['label'] for q in e},{0,1})
    def test_43_single_class_calibration_rejected(self):
        e=correctness_samples(sample(),gt(),'P02_01')
        with self.assertRaises(TrainingProtocolError):fit_correctness_calibrator(e*3)
    def test_44_calibration_deterministic(self):
        x=[{'label':i%2,'features':[.5,.2,.9,1.,0.],'source_score':.5} for i in range(30)]
        self.assertEqual(fit_correctness_calibrator(x),fit_correctness_calibrator(x))
    def test_45_calibration_probability(self):
        self.assertGreaterEqual(calibrated_correctness([.5]*5,[0]*6),0)
        self.assertLessEqual(calibrated_correctness([.5]*5,[0]*6),1)
    def test_46_calibration_prohibits_nonfinite(self):
        with self.assertRaises(TrainingProtocolError):calibrated_correctness([float('nan')]*5,[0]*6)
    def test_47_reliability_counts(self):
        x=[{'label':i%2,'features':[.5,.2,.9,1.,0.],'source_score':.5} for i in range(30)]
        m=calibration_metrics(x,[0]*6)
        self.assertEqual(sum(b['count'] for b in m['trained_correctness_calibrator']['reliability_bins']),30)
    def test_48_brier_bounded(self):
        x=[{'label':i%2,'features':[.5,.2,.9,1.,0.],'source_score':.5} for i in range(30)]
        m=calibration_metrics(x,[0]*6)
        self.assertTrue(0<=m['trained_correctness_calibrator']['binary_brier']<=1)
    def test_49_calibration_not_action_classifier(self):
        x=[{'label':i%2,'features':[.5,.2,.9,1.,0.],'source_score':.5} for i in range(30)]
        self.assertTrue(calibration_metrics(x,[0]*6)['does_not_change_action_predictions'])
    def test_50_e2e_calibration_in_artifact(self):
        test=EndToEndTests('test_33_end_to_end_train_dev_audit')
        test.setUp()
        try:
            tr=runner.run_train(test.root,test.manifest)
            self.assertEqual(len(json.loads(Path(tr['weights_file']).read_text())['correctness_calibrator_weights']),6)
            dev=runner.run_development(test.root,test.manifest)
            result=json.loads(Path(dev['report']).read_text())
            self.assertIn('trained_correctness_calibrator',result['per_video'][0]['calibration'])
        finally:test.tmp.cleanup()

if __name__=='__main__':unittest.main()
