"""Deterministic, synthetic regression tests for v0.13 post-hoc error taxonomy."""
import json
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from actionlens.epic_actions import Action
from actionlens.temporal_error_audit_v130 import audit_method,all_methods,ErrorAuditError,THRESHOLDS,METHODS
from actionlens.temporal_refinement_v120 import PRESET_IDS
from test_v110_performance_statistics import fixture,groundtruth
import temporal_error_review_v130 as runner
from temporal_experiments_v120 import build_report,comparison


def gt(start,end,verb=1,noun=2,id='g'):
    return Action('P01_11',id,start,end,'do','thing',verb,noun)


def p(start,end,verb=1,noun=2,confidence=.9):
    return dict(video_id='P01_11',start=start,end=end,verb_class=verb,noun_class=noun,confidence=confidence)


class TaxonomyTests(unittest.TestCase):
    def test_accurate_match(self):
        r=audit_method([gt(0,3)],[p(0,3)],video_id='P01_11',duration=10,tiou=.5)
        self.assertEqual((r['true_positives'],r['false_positives'],r['false_negatives']),(1,0,0))
        self.assertEqual(r['matched_boundary_errors_seconds']['mean_start_absolute_error'],0)
    def test_start_and_end_error(self):
        r=audit_method([gt(1,5)],[p(2,6)],video_id='P01_11',duration=10,tiou=.3)
        self.assertEqual(r['true_positives'],1)
        self.assertEqual(r['matched_boundary_errors_seconds']['mean_end_absolute_error'],1)
    def test_unmatched_background(self):
        r=audit_method([gt(0,2)],[p(7,8)],video_id='P01_11',duration=10,tiou=.3)
        self.assertEqual(r['false_positive_reasons']['no_annotated_temporal_overlap'],1)
        self.assertEqual(r['false_negative_reasons']['no_prediction_overlap'],1)
    def test_wrong_pair_overlap(self):
        r=audit_method([gt(0,4)],[p(1,3,5,7)],video_id='P01_11',duration=10,tiou=.3)
        self.assertEqual(r['false_positive_reasons']['wrong_pair_overlapping_annotated_action'],1)
        self.assertEqual(r['false_negative_reasons']['overlapping_wrong_pair'],1)
    def test_boundary_mismatch(self):
        r=audit_method([gt(0,10)],[p(0,1)],video_id='P01_11',duration=10,tiou=.5)
        self.assertEqual(r['false_positive_reasons']['same_pair_boundary_or_overlap_error'],1)
        self.assertEqual(r['false_negative_reasons']['same_pair_unmatched_or_boundary_error'],1)
    def test_duplicate_same_pair(self):
        r=audit_method([gt(0,4)], [p(0,4,confidence=.9),p(1,4,confidence=.8)],video_id='P01_11',duration=10,tiou=.5)
        self.assertEqual(r['true_positives'],1)
        self.assertEqual(r['false_positive_reasons']['duplicate_same_pair'],1)
    def test_missing_gt(self):
        with self.assertRaises(ErrorAuditError):audit_method([],[],video_id='P01_11',duration=10)
    def test_mixed_gt(self):
        with self.assertRaises(ErrorAuditError):audit_method([Action('P01_01','n',1,2,'v','n',1,2)],[],video_id='P01_11',duration=10)
    def test_nan_threshold(self):
        with self.assertRaises(ErrorAuditError):audit_method([gt(0,2)],[p(0,2)],video_id='P01_11',duration=10,tiou=float('nan'))
    def test_bool_threshold(self):
        with self.assertRaises(ErrorAuditError):audit_method([gt(0,2)],[p(0,2)],video_id='P01_11',duration=10,tiou=True)
    def test_gt_end_outside_video(self):
        with self.assertRaises(ErrorAuditError):audit_method([gt(0,20)],[],video_id='P01_11',duration=10)
    def test_invalid_prediction_range(self):
        with self.assertRaises(ValueError):audit_method([gt(0,2)],[p(11,12)],video_id='P01_11',duration=10)
    def test_no_events_recall_zero(self):
        r=audit_method([gt(0,2)],[],video_id='P01_11',duration=10)
        self.assertEqual((r['true_positives'],r['false_positives'],r['false_negatives']),(0,0,1))
    def test_no_details_option(self):
        r=audit_method([gt(0,2)],[p(0,2)],video_id='P01_11',duration=10,include_event_details=False)
        self.assertNotIn('event_review',r)
    def test_two_true_positives(self):
        r=audit_method([gt(0,2,id='a'),gt(4,6,id='b')],[p(0,2),p(4,6)],video_id='P01_11',duration=10)
        self.assertEqual(r['true_positives'],2)
    def test_wrong_class_do_not_match(self):
        r=audit_method([gt(0,2,1,2)],[p(0,2,1,3)],video_id='P01_11',duration=10)
        self.assertEqual(r['true_positives'],0)
    def test_confidence_ties_are_deterministic(self):
        events=[p(0,3,confidence=.5),p(1,4,confidence=.5)]
        a=audit_method([gt(0,4)],events,video_id='P01_11',duration=10)
        b=audit_method([gt(0,4)],events,video_id='P01_11',duration=10)
        self.assertEqual(a,b)
    def test_fp_type_counts_add_up(self):
        r=audit_method([gt(0,2)],[p(4,6),p(0,1,5,6)],video_id='P01_11',duration=10)
        self.assertEqual(sum(r['false_positive_reasons'].values()),r['false_positives'])
        self.assertEqual(sum(r['false_negative_reasons'].values()),r['false_negatives'])
    def test_full_ensemble_methods(self):
        f=fixture();exp=build_report(f,'a'*64)
        r=all_methods(groundtruth(),f['event_predictions'],exp['candidates'],video_id='P01_11',duration=f['model']['video_duration'])
        self.assertEqual(set(r['methods']),set(METHODS))
        self.assertIsNone(r['selected_method'])
        self.assertEqual(len(r['methods'][METHODS[0]]['thresholds']),len(THRESHOLDS))
    def test_extra_method_rejected(self):
        f=fixture();c=build_report(f,'a'*64)['candidates'];c['TAMPERED']={}
        with self.assertRaises(ErrorAuditError):all_methods(groundtruth(),f['event_predictions'],c,video_id='P01_11',duration=f['model']['video_duration'])
    def test_html_escapes_attack(self):
        d={'status':'ONE_VIDEO_EXPLORATORY_ERROR_TAXONOMY_NOT_HELDOUT','video_id':'<script>evil()</script>',
           'methods':{name:{'source_events':0,'internal_map':0.0,'thresholds':[{'tiou':t,'f1':0,'true_positives':0,
                'false_positives':0,'false_negatives':0,'false_positive_reasons':{},'false_negative_reasons':{},
                'matched_boundary_errors_seconds':{'mean_start_absolute_error':None,'mean_end_absolute_error':None}}
                for t in THRESHOLDS]} for name in METHODS},
           'review_details':{name:{str(t):{'false_positives':[]} for t in THRESHOLDS} for name in METHODS}}
        h=runner.dashboard(d,{},{});self.assertIn('&lt;script&gt;',h);self.assertNotIn('<script>evil()',h)
    def test_runner_blocks_missing_comparison(self):
        f=fixture()
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with patch.object(runner,'verified_model',return_value=(f,'a'*64)), \
                 patch.object(runner,'read_actions',return_value=groundtruth()):
                with self.assertRaises(ValueError):runner.compute(root,'P01_11')
    def test_runner_rejects_bad_video_id(self):
        with self.assertRaises(ValueError):runner.run(Path('/tmp'),'../bad','generate')
    def test_runner_evidence_reproduction(self):
        f=fixture();raw=build_report(f,'a'*64);gt_list=groundtruth()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            folder=root/'datasets/epic_kitchens/annotations_source';folder.mkdir(parents=True)
            (folder/'EPIC_100_validation.csv').write_text('placeholder')
            past=root/'reports/v120/P01_11_exploratory_temporal_comparison.json';past.parent.mkdir(parents=True)
            past.write_text(json.dumps(comparison(f,raw,gt_list)))
            with patch.object(runner,'verified_model',return_value=(f,'a'*64)),\
                 patch.object(runner,'read_actions',return_value=gt_list),\
                 patch.object(runner,'_labels',return_value=({},{})):
                result=runner.run(root,'P01_11','generate');self.assertIn('GENERATED',result['status'])
                audit=runner.run(root,'P01_11','audit');self.assertIn('REPRODUCIBLE',audit['status'])
                report=Path(result['report']);obj=json.loads(report.read_text());obj['selected_method']='PREFER_PRECISION'
                report.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):runner.run(root,'P01_11','audit')

if __name__=='__main__':unittest.main()
