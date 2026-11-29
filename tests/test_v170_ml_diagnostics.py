"""v0.17: train-only ablations, frozen dev evidence, integrity and separation."""
from __future__ import annotations
import copy
import json
import math
import sys
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from actionlens.ml_diagnostics_v170 import development_review,participant_balanced_fit,rank_only_ablation,lopo_train_participants
from actionlens.trainable_reranker_v150 import TrainingProtocolError,make_examples,FEATURES
from test_v150_train_reranker import sample,gt


def devdata():
    fit={'status':'TRAIN_FIT_ONLY_NO_DEV_EVIDENCE','protocol_sha256':'a'*64,
         'training_data':{'eligible':644,'recoverable':449,'outside_top5':195,
                          'per_video':[{'video_id':'P02_01','eligible':70,'top5_recoverable':45},
                                       {'video_id':'P03_02','eligible':153,'top5_recoverable':116},
                                       {'video_id':'P04_01','eligible':421,'top5_recoverable':288}]}}
    def r(vid,pid,n,b,c,corrected,err,brier,cal,mp,mp2):
        return {'video_id':vid,'participant_id':pid,'eligible':n,'baseline_correct':b,'candidate_correct':c,
                'corrected':corrected,'introduced_errors':err,'baseline_internal_map':mp,
                'candidate_internal_map':mp2,'calibration':{'eligible':n,
                   'raw_top1_score_as_correctness_proxy':{'binary_brier':brier},
                   'trained_correctness_calibrator':{'binary_brier':cal}}}
    dev={'status':'DEVELOPMENT_ONLY_NOT_HELDOUT_OR_OFFICIAL_SCORE','protocol_sha256':'a'*64,
        'automatic_promotion':False,'original_tsm_outputs_modified':False,
        'grouped_results':{'participant_groups':2,'confidence_interval':None,'promoted_to_production':False},
        'per_video':[r('P05_01','P05',53,17,18,1,0,.253906,.246567,.215429,.223905),
                     r('P06_01','P06',30,15,15,0,0,.218161,.219175,.349673,.349020)]}
    return dev,fit


class DevelopmentReviewTests(unittest.TestCase):
    def test_basic_results(self):
        d,f=devdata();r=development_review(d,f)
        self.assertEqual(r['eligible_windows'],83)
        self.assertEqual(r['net_corrections'],1)
        self.assertEqual(r['pooled_original_pair_agreement'],.385542)
        self.assertEqual(r['pooled_candidate_pair_agreement'],.397590)
        self.assertEqual(r['pooled_brier_difference'],-.004320)
        self.assertFalse(r['automatic_promotion'])
    def test_determinism(self):
        d,f=devdata();self.assertEqual(development_review(d,f),development_review(d,f))
    def test_no_source_mutation(self):
        d,f=devdata();original=copy.deepcopy((d,f));development_review(d,f)
        self.assertEqual((d,f),original)
    def test_reject_mismatched_protocol(self):
        d,f=devdata();f['protocol_sha256']='b'*64
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_auto_promote(self):
        d,f=devdata();d['automatic_promotion']=True
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_modified_original_outputs(self):
        d,f=devdata();d['original_tsm_outputs_modified']=True
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_bad_counts(self):
        d,f=devdata();d['per_video'][0]['corrected']=2
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_same_development_participant(self):
        d,f=devdata();d['per_video'][1]['participant_id']='P05';d['per_video'][1]['video_id']='P05_99'
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_p01(self):
        d,f=devdata();d['per_video'][1]['participant_id']='P01';d['per_video'][1]['video_id']='P01_11'
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_nan(self):
        d,f=devdata();d['per_video'][0]['calibration']['raw_top1_score_as_correctness_proxy']['binary_brier']=float('nan')
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_invalid_brier(self):
        d,f=devdata();d['per_video'][0]['calibration']['raw_top1_score_as_correctness_proxy']['binary_brier']=1.1
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_wrong_group_claim(self):
        d,f=devdata();d['grouped_results']['participant_groups']=7
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_fake_ci(self):
        d,f=devdata();d['grouped_results']['confidence_interval']=[.1,.2]
        with self.assertRaises(TrainingProtocolError):development_review(d,f)
    def test_reject_invalid_status(self):
        d,f=devdata();d['status']='OFFICIAL_CHALLENGE_WINNER'
        with self.assertRaises(TrainingProtocolError):development_review(d,f)


class AblationTests(unittest.TestCase):
    def make(self):
        return {pid:(sample(pid+'_01'),gt(pid+'_01')) for pid in ['P02','P03','P04']}
    def test_group_balanced_model(self):
        data=self.make();groups={}
        for pid,(report,truth) in data.items():groups[pid]=make_examples(report,truth,report['raw_windows'][0]['video_id'])[0]
        w,info=participant_balanced_fit(groups)
        self.assertEqual(len(w),len(FEATURES))
        self.assertTrue(all(math.isfinite(x) for x in w))
        self.assertEqual(info['training_participants'],3)
    def test_group_balanced_determinism(self):
        data=self.make();groups={}
        for pid,(report,truth) in data.items():groups[pid]=make_examples(report,truth,report['raw_windows'][0]['video_id'])[0]
        self.assertEqual(participant_balanced_fit(groups),participant_balanced_fit(groups))
    def test_group_balanced_requires_multiple(self):
        with self.assertRaises(TrainingProtocolError):participant_balanced_fit({'P02':[]})
    def test_group_balanced_reject_p01(self):
        with self.assertRaises(TrainingProtocolError):participant_balanced_fit({'P01':[{}],'P02':[{}]})
    def test_rank_only_zeros_context(self):
        r=sample('P02_01');ex=make_examples(r,gt('P02_01'),'P02_01')[0]*2
        w,info=rank_only_ablation(ex)
        self.assertEqual(w[3:],[0.]*(len(FEATURES)-3))
        self.assertEqual(info['feature_ablation'],'rank_score_only')
    def test_lopo_three_folds(self):
        r=lopo_train_participants(self.make())
        self.assertEqual(len(r['train_only_folds']),3)
        self.assertEqual(set(r['aggregates']),{'original_v150_9_feature','balanced_9_feature','rank_score_only'})
        self.assertFalse(r['development_participants_loaded'])
        self.assertIsNone(r['selected_method'])
    def test_lopo_determinism(self):
        self.assertEqual(lopo_train_participants(self.make()),lopo_train_participants(self.make()))
    def test_lopo_reject_two_participants(self):
        r=self.make();del r['P04']
        with self.assertRaises(TrainingProtocolError):lopo_train_participants(r)
    def test_lopo_reject_p01(self):
        r=self.make();r['P01']=r.pop('P04')
        with self.assertRaises(TrainingProtocolError):lopo_train_participants(r)
    def test_lopo_reject_inconsistent_video(self):
        r=self.make();r['P03']=(sample('P09_99'),gt('P09_99'))
        with self.assertRaises(TrainingProtocolError):lopo_train_participants(r)
    def test_lopo_no_source_mutation(self):
        d=self.make();clone=copy.deepcopy(d)
        lopo_train_participants(d)
        self.assertEqual(d,clone)

if __name__=='__main__':unittest.main()
