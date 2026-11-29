"""ActionLens v0.19: train-only model recovery and provenance regression tests."""
from __future__ import annotations
import json
from pathlib import Path
from dataclasses import replace
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tests'))
from test_v180_model_improvement import Fixture
from actionlens.epic_actions import Action
from actionlens.training_cohort_v160 import file_digest,write_report,read_json,CHECKPOINT_REL
from actionlens.model_improvement_v180 import training_plan,digest_dict,candidate_path,evidence_path,ImprovementError
from actionlens.head_failure_v190 import (
    FOLDS,DIAGNOSTIC_REL,TRAIN_COVERAGE_REL,PLAN_REL,
    _finite,read_only_failure_postmortem,balanced_clip_selection,
    class_coverage_atlas,conservative_lopo_plan,audit_frozen_lopo,
    lopo_weight_path,lopo_result_path,verify_native_lopo_source,
    audit_lopo_receipts,write_once,report_html,native_train_and_score_lopo,
)


def action(n:int,v:int=1,noun:int=2,vid:str='P02_01'):
    return Action(video_id=vid,narration_id=f'{vid}_{n}',start=float(n),end=float(n+1),
                  verb='verb',noun='noun',verb_class=v,noun_class=noun)

class SamplingTests(unittest.TestCase):
    def test_001_determinism(self):
        a=[action(i,v=i%3,noun=i%4) for i in range(50)]
        self.assertEqual(balanced_clip_selection(a),balanced_clip_selection(list(reversed(a))))
    def test_002_diverse_before_repeats(self):
        a=[action(i,v=0,noun=0) for i in range(30)]+[action(30,1,1),action(31,2,2)]
        chosen=balanced_clip_selection(a,3)
        self.assertEqual(len({(x['verb_class'],x['noun_class']) for x in chosen}),3)
    def test_003_capped(self):
        self.assertEqual(len(balanced_clip_selection([action(i) for i in range(200)],96)),96)
    def test_004_can_select_everything(self):
        self.assertEqual(len(balanced_clip_selection([action(i) for i in range(11)])),11)
    def test_005_invalid_zero(self):
        with self.assertRaises(ImprovementError):balanced_clip_selection([action(0)],0)
    def test_006_invalid_bool(self):
        with self.assertRaises(ImprovementError):balanced_clip_selection([action(0)],True)
    def test_007_invalid_string(self):
        with self.assertRaises(ImprovementError):balanced_clip_selection([action(0)],'2')
    def test_008_invalid_large(self):
        with self.assertRaises(ImprovementError):balanced_clip_selection([action(0)],257)
    def test_009_empty(self):
        with self.assertRaises(ImprovementError):balanced_clip_selection([])
    def test_010_reject_out_of_range(self):
        with self.assertRaises(ImprovementError):balanced_clip_selection([action(1,100,3)])
    def test_011_reject_long(self):
        a=replace(action(0),end=30)
        with self.assertRaises(ImprovementError):balanced_clip_selection([a])
    def test_012_reject_duplicate_narration(self):
        with self.assertRaises(ImprovementError):balanced_clip_selection([action(1),action(1)])
    def test_013_finite(self):
        self.assertEqual(_finite('2.5','x'),2.5)
        for v in (True,'abc',float('nan'),float('inf')):
            with self.assertRaises(ImprovementError):_finite(v,'x')

class EvidenceTests(Fixture):
    def setUp(self):
        super().setUp()
        proto,report=self.evidence()
        self.head_plan=training_plan(self.root,proto,report)
        write_report(self.root/'reports/v180/tsm_head_training_plan.json',self.head_plan)
        self.weight=candidate_path(self.root,self.head_plan)
        self.weight.parent.mkdir(parents=True,exist_ok=True)
        self.weight.write_bytes(b'fixture-conservative-head')
        fit={
            'status':'NATIVE_HEAD_ONLY_FITTED_NOT_PROMOTED',
            'plan_sha256':digest_dict(self.head_plan),
            'candidate_head_sha256':file_digest(self.weight),
            'base_checkpoint_sha256':file_digest(self.root/CHECKPOINT_REL),
            'automatic_promotion':False,
            'train_history':[
                {'epoch':1,'train_clip_count':96,'mean_train_verb_plus_noun_cross_entropy':3.2},
                {'epoch':2,'train_clip_count':96,'mean_train_verb_plus_noun_cross_entropy':2.8},
            ]
        }
        self.fit_path=evidence_path(self.root,self.head_plan)
        write_report(self.fit_path,fit)
        self.dev_path=self.root/'reports/v180'/('head_dev_'+digest_dict(self.head_plan)[:16]+'.json')
        self.dev={
            'status':'HEAD_ONLY_DEVELOPMENT_ONE_SHOT_NOT_INDEPENDENT_NOT_PROMOTED',
            'plan_sha256':digest_dict(self.head_plan),
            'candidate_head_sha256':file_digest(self.weight),'automatic_promotion':False,
            'mean_participant_delta_pair_agreement':-.15,
            'mean_participant_delta_internal_temporal_map':-.05,
            'per_video':[
                {'video_id':'P05_01','eligible_midpoint_windows':10,'baseline_correct':6,'candidate_correct':4,
                 'corrected_errors':0,'introduced_errors':2,'delta_pair_agreement':-.2,
                 'baseline_internal_temporal_map':.3,'candidate_internal_temporal_map':.23,'delta_internal_temporal_map':-.07},
                {'video_id':'P06_01','eligible_midpoint_windows':10,'baseline_correct':6,'candidate_correct':5,
                 'corrected_errors':1,'introduced_errors':2,'delta_pair_agreement':-.1,
                 'baseline_internal_temporal_map':.2,'candidate_internal_temporal_map':.17,'delta_internal_temporal_map':-.03},
            ],
        }
        write_report(self.dev_path,self.dev)

    def test_014_valid_postmortem(self):
        got=read_only_failure_postmortem(self.root)
        self.assertEqual(got['mean_participant_pair_delta'],-.15)
        self.assertEqual(got['mean_participant_temporal_map_delta'],-.05)
        self.assertEqual(got['mean_training_loss_change'],-.4)
        self.assertFalse(got['development_labels_opened'])
    def test_015_reject_bad_candidate(self):
        self.weight.write_bytes(b'altered')
        with self.assertRaises(ImprovementError):read_only_failure_postmortem(self.root)
    def test_016_reject_missing_dev(self):
        self.dev_path.unlink()
        with self.assertRaises(ImprovementError):read_only_failure_postmortem(self.root)
    def test_017_reject_dev_duplicate(self):
        bad=read_json(self.dev_path);bad['per_video'][1]['video_id']='P05_01';write_report(self.dev_path,bad)
        with self.assertRaises(ImprovementError):read_only_failure_postmortem(self.root)
    def test_018_reject_correction_math(self):
        bad=read_json(self.dev_path);bad['per_video'][0]['introduced_errors']=3;write_report(self.dev_path,bad)
        with self.assertRaises(ImprovementError):read_only_failure_postmortem(self.root)
    def test_019_reject_mean_math(self):
        bad=read_json(self.dev_path);bad['mean_participant_delta_pair_agreement']=.2;write_report(self.dev_path,bad)
        with self.assertRaises(ImprovementError):read_only_failure_postmortem(self.root)
    def test_020_no_promotion(self):
        bad=read_json(self.dev_path);bad['automatic_promotion']=True;write_report(self.dev_path,bad)
        with self.assertRaises(ImprovementError):read_only_failure_postmortem(self.root)
    def test_021_reject_1epoch(self):
        bad=read_json(self.fit_path);bad['train_history'].pop();write_report(self.fit_path,bad)
        with self.assertRaises(ImprovementError):read_only_failure_postmortem(self.root)
    def test_022_coverage(self):
        report=class_coverage_atlas(self.root)
        self.assertEqual(report['original_total_clips'],6)
        self.assertFalse(report['P05_P06_or_P01_labels_loaded'])
        self.assertEqual(report['expanded_total_clips'],6)
    def test_023_lopo_folds(self):
        plan=conservative_lopo_plan(self.root)
        self.assertEqual([x['heldout_participant'] for x in plan['folds']],list(FOLDS))
        self.assertIs(audit_frozen_lopo(self.root,plan),plan)
    def test_024_lopo_disjoint(self):
        plan=conservative_lopo_plan(self.root)
        for fold in plan['folds']:
            self.assertNotIn(fold['heldout_participant'],fold['training_participants'])
            self.assertEqual(len(fold['train_videos']),2)
            self.assertTrue({'P05','P06','P01'}.isdisjoint(fold['training_participants']))
    def test_025_reject_plan_tamper(self):
        plan=conservative_lopo_plan(self.root);plan['lr']=.1
        with self.assertRaises(ImprovementError):audit_frozen_lopo(self.root,plan)
    def test_026_reject_folds_tamper(self):
        plan=conservative_lopo_plan(self.root);plan['folds'][0]['training_participants']=['P02','P03']
        with self.assertRaises(ImprovementError):audit_frozen_lopo(self.root,plan)
    def test_027_reject_candidate_overwrite(self):
        plan=conservative_lopo_plan(self.root);path=lopo_weight_path(self.root,plan,'P02')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('old')
        with self.assertRaises(ImprovementError):verify_native_lopo_source(self.root,plan,'P02')
    def test_028_missing_cuda_authorization(self):
        plan=conservative_lopo_plan(self.root)
        with patch('actionlens.head_failure_v190.verify_native_lopo_source',side_effect=ImprovementError('No permission')):
            with self.assertRaises(ImprovementError):native_train_and_score_lopo(self.root,plan,'P02')
    def test_029_audit_before_native(self):
        plan=conservative_lopo_plan(self.root)
        audit=audit_lopo_receipts(self.root,plan)
        self.assertEqual(audit['status'],'TRAIN_ONLY_LOPO_INCOMPLETE')
        self.assertEqual(audit['missing'],list(FOLDS))
    def test_030_reject_orphan_weight(self):
        plan=conservative_lopo_plan(self.root)
        path=lopo_weight_path(self.root,plan,'P02');path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'a')
        with self.assertRaises(ImprovementError):audit_lopo_receipts(self.root,plan)
    def test_031_reject_orphan_result(self):
        plan=conservative_lopo_plan(self.root)
        path=lopo_result_path(self.root,plan,'P02');write_report(path,{})
        with self.assertRaises(ImprovementError):audit_lopo_receipts(self.root,plan)
    def test_032_audit_correct_receipt(self):
        plan=conservative_lopo_plan(self.root)
        path=lopo_weight_path(self.root,plan,'P02');path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'candidate')
        write_report(lopo_result_path(self.root,plan,'P02'),{
            'status':'TRAIN_ONLY_LOPO_SINGLE_FOLD_COMPLETE_NO_PROMOTION',
            'heldout_train_participant':'P02','heldout_train_video':'P02_01','train_participants':['P03','P04'],
            'plan_sha256':digest_dict(plan),'candidate_head_sha256':file_digest(path),
            'protected_checkpoint_sha256':plan['checkpoint_sha256'],
            'automatic_promotion':False,'development_labels_read':False,'validation_labels_read':False,
            'eligible_midpoint_windows':10,'candidate_correct':3,'original_correct':2,
            'corrected':1,'introduced':0,'delta_pair_agreement':.1,'delta_internal_temporal_map':.01,
            'candidate_internal_temporal_map':.25,'baseline_internal_temporal_map':.24})
        result=audit_lopo_receipts(self.root,plan)
        self.assertEqual(len(result['completed']),1)
        self.assertEqual(result['missing'],['P03','P04'])
    def test_033_audit_all_folds(self):
        plan=conservative_lopo_plan(self.root)
        for pid in FOLDS:
            w=lopo_weight_path(self.root,plan,pid);w.parent.mkdir(parents=True,exist_ok=True);w.write_bytes(pid.encode())
            write_report(lopo_result_path(self.root,plan,pid),{
                'status':'TRAIN_ONLY_LOPO_SINGLE_FOLD_COMPLETE_NO_PROMOTION',
                'heldout_train_participant':pid,'heldout_train_video':pid+'_01','train_participants':[p for p in FOLDS if p!=pid],
                'plan_sha256':digest_dict(plan),'candidate_head_sha256':file_digest(w),
                'protected_checkpoint_sha256':plan['checkpoint_sha256'],
                'automatic_promotion':False,'development_labels_read':False,'validation_labels_read':False,
                'eligible_midpoint_windows':10,'candidate_correct':3,'original_correct':2,
                'corrected':1,'introduced':0,'delta_pair_agreement':.1,'delta_internal_temporal_map':.01,
                'candidate_internal_temporal_map':.25,'baseline_internal_temporal_map':.24})
        result=audit_lopo_receipts(self.root,plan)
        self.assertEqual(result['status'],'TRAIN_ONLY_LOPO_ALL_FOLDS_COMPLETE_NOT_HELDOUT')
        self.assertAlmostEqual(result['mean_participant_delta_pair_agreement'],.1)
    def test_034_write_once_no_clobber(self):
        path=self.root/'reports/v190/x.json'
        write_once(path,{'a':1});write_once(path,{'a':1})
        with self.assertRaises(ImprovementError):write_once(path,{'a':2})
    def test_035_report_html(self):
        page=report_html(read_only_failure_postmortem(self.root),class_coverage_atlas(self.root),conservative_lopo_plan(self.root))
        self.assertIn('No candidate promoted',page)
        self.assertIn('P05_01',page)
        self.assertIn('P02',page)
    def test_036_preserve_checkpoint(self):
        prior=file_digest(self.root/CHECKPOINT_REL)
        class_coverage_atlas(self.root);conservative_lopo_plan(self.root);read_only_failure_postmortem(self.root)
        self.assertEqual(file_digest(self.root/CHECKPOINT_REL),prior)

if __name__=='__main__':unittest.main()
