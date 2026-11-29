"""v0.14 regression: frozen top-5 DP, error attribution, protocol and evidence safety."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from test_v110_performance_statistics import fixture,groundtruth
from actionlens.performance_advanced_v140 import (
    frozen_sequence_candidate,model_profile,supervised_profile,dashboard,_reliability,_category,AdvancedStatisticsError)
from actionlens.multivideo_advanced_v140 import (
    validate_locked_protocol,grouped_paired_summary,BenchmarkProtocolError,BASELINE,CANDIDATE,LOCKED_PROTOCOL)
import advanced_statistics_v140 as runner


def protocol():
    return {'protocol':LOCKED_PROTOCOL,'frozen_before_scoring':True,
      'selection_rule':'NO_AUTOMATIC_WINNER_SELECTION',
      'predictions_locked_before_ground_truth':True,
      'baseline_id':BASELINE,'candidate_id':CANDIDATE,
      'training_participant_ids':['P80','P81'],
      'videos':[{'video_id':f'P{i:02}_01','participant_id':f'P{i:02}',
                 'inspection_status':'new_uninspected'} for i in range(1,6)]}

def metrics():
    return [{'video_id':r['video_id'],'methods':{
        BASELINE:{'internal_map':.15+j*.01,'midpoint_pair_agreement':.4+j*.01},
        CANDIDATE:{'internal_map':.20+j*.01,'midpoint_pair_agreement':.42+j*.01}}}
        for j,r in enumerate(protocol()['videos'])]

class FrozenCandidateTests(unittest.TestCase):
    def test_01_valid_report(self):
        c=frozen_sequence_candidate(fixture());self.assertEqual(c['source_windows'],10)
    def test_02_determinism(self):
        f=fixture();self.assertEqual(frozen_sequence_candidate(f),frozen_sequence_candidate(f))
    def test_03_original_untouched(self):
        f=fixture();original=copy.deepcopy(f);frozen_sequence_candidate(f);self.assertEqual(f,original)
    def test_04_absent_gt(self):
        with patch.object(runner,'read_actions',side_effect=AssertionError('annotation leakage')):
            frozen_sequence_candidate(fixture())
    def test_05_partial_blocked(self):
        f=fixture();f['model']['full_video_processed']=False
        with self.assertRaises(ValueError):frozen_sequence_candidate(f)
    def test_06_top5_duplicate_rejected(self):
        f=fixture();f['raw_windows'][0]['top5'][1]=f['raw_windows'][0]['top5'][0]
        with self.assertRaises(ValueError):frozen_sequence_candidate(f)
    def test_07_invalid_nan_score_rejected(self):
        f=fixture();f['raw_windows'][0]['confidence']=float('nan')
        with self.assertRaises(ValueError):frozen_sequence_candidate(f)
    def test_08_only_top5_picks(self):
        f=fixture();c=frozen_sequence_candidate(f)
        for row,decision in zip(f['raw_windows'],c['decoded_windows']):
            self.assertIn((decision['verb_class'],decision['noun_class']),[(q['verb_class'],q['noun_class']) for q in row['top5']])
    def test_09_disjoint_events(self):
        c=frozen_sequence_candidate(fixture());self.assertTrue(all(a['end']<=b['start']+1e-5 for a,b in zip(c['candidate_events'],c['candidate_events'][1:])))
    def test_10_valid_confidences(self):
        c=frozen_sequence_candidate(fixture())
        self.assertTrue(all(0<=x['confidence']<=1 for x in c['candidate_events']))
    def test_11_no_selected_winner(self):
        c=frozen_sequence_candidate(fixture());self.assertFalse(c['winner_selected'])
    def test_12_fixed_parameters(self):
        c=frozen_sequence_candidate(fixture());self.assertEqual(c['parameters']['transition_penalty'],0.55)
    def test_13_model_profile_is_descriptive(self):
        p=model_profile(fixture(),frozen_sequence_candidate(fixture()))
        self.assertEqual(p['status'],'ANNOTATION_FREE_MODEL_EVIDENCE_NOT_ACCURACY')
        self.assertNotIn('accuracy',p)
    def test_14_top5_mass_bounded(self):
        p=model_profile(fixture(),frozen_sequence_candidate(fixture()))
        self.assertGreaterEqual(p['top5_mass_mean'],0);self.assertLessEqual(p['top5_mass_mean'],1)
    def test_15_candidate_prevents_mixed_video(self):
        f=fixture();f['raw_windows'][0]['video_id']='P98_01'
        with self.assertRaises(ValueError):frozen_sequence_candidate(f)
    def test_16_produces_no_gt_dashboard(self):
        f=fixture();p=model_profile(f,frozen_sequence_candidate(f));h=dashboard(p,None)
        self.assertIn('Supervised evidence withheld',h)
        self.assertNotIn('Top-1 pair agreement',h)

class SupervisedStatisticsTests(unittest.TestCase):
    def test_17_annotation_agreement(self):
        f=fixture();s=supervised_profile(f,frozen_sequence_candidate(f),groundtruth())
        self.assertGreater(s['eligible_midpoint_windows'],0)
    def test_18_taxonomy_sums(self):
        f=fixture();s=supervised_profile(f,frozen_sequence_candidate(f),groundtruth())
        self.assertEqual(sum(s['recognition_error_attribution'].values()),s['eligible_midpoint_windows'])
    def test_19_top5_upper_bound(self):
        f=fixture();s=supervised_profile(f,frozen_sequence_candidate(f),groundtruth())
        self.assertGreaterEqual(s['top5_pair_recoverable_fraction'],s['original_top1_pair_agreement'])
    def test_20_candidate_confusion_counts(self):
        f=fixture();s=supervised_profile(f,frozen_sequence_candidate(f),groundtruth())
        c=s['frozen_candidate_recognition']
        self.assertEqual(c['candidate_correct'],c['original_correct']+c['corrected_original_errors']-c['introduced_new_errors'])
    def test_21_reliability_bins(self):
        s=_reliability([{'score':.7,'pair_ok':1,'window_index':0},{'score':.8,'pair_ok':0,'window_index':1}])
        self.assertEqual(sum(q['count'] for q in s['ten_bin_reliability']),2)
        self.assertEqual(s['sample_count'],2)
    def test_22_brier_valid(self):
        s=_reliability([{'score':1.,'pair_ok':1,'window_index':0},{'score':0.,'pair_ok':0,'window_index':1}])
        self.assertEqual(s['top1_binary_correctness_brier'],0.)
    def test_23_risk_coverage_end(self):
        s=_reliability([{'score':.7,'pair_ok':1,'window_index':0},{'score':.2,'pair_ok':0,'window_index':1}])
        self.assertEqual(s['selective_risk_coverage'][-1]['retention'],1)
    def test_24_macro_class_no_nan(self):
        r=_category([1,1,2],[2,2,2]);self.assertIsNotNone(r['macro_f1'])
    def test_25_tiou_evaluated(self):
        f=fixture();s=supervised_profile(f,frozen_sequence_candidate(f),groundtruth())
        self.assertEqual(len(s['temporal_detection']['baseline']['per_iou']),5)
    def test_26_mixed_gt_rejected(self):
        f=fixture();g=groundtruth();g[0]=g[0].__class__('bad',g[0].narration_id,g[0].start,g[0].end,g[0].verb,g[0].noun,g[0].verb_class,g[0].noun_class)
        with self.assertRaises(AdvancedStatisticsError):supervised_profile(f,frozen_sequence_candidate(f),g)
    def test_27_bad_candidate_rejected(self):
        f=fixture();c=frozen_sequence_candidate(f);c['decoded_windows']=[]
        with self.assertRaises(AdvancedStatisticsError):supervised_profile(f,c,groundtruth())
    def test_28_html_escaped(self):
        f=fixture();p=model_profile(f,frozen_sequence_candidate(f));p['video_id']='<img src=x onerror=alert(1)>'
        h=dashboard(p,None);self.assertIn('&lt;img',h);self.assertNotIn('<img src=x',h)
    def test_29_annotated_dashboard(self):
        f=fixture();p=model_profile(f,frozen_sequence_candidate(f));s=supervised_profile(f,frozen_sequence_candidate(f),groundtruth())
        h=dashboard(p,s);self.assertIn('Risk–coverage',h);self.assertIn('Macro F1',h)
    def test_30_audit_rejects_changed_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.object(runner,'source',return_value=(fixture(),'a'*64)):
                runner.run(root,'P01_11','model-only')
                self.assertIn('REPRODUCIBLE',runner.run(root,'P01_11','audit')['status'])
                path=root/'reports/v140/P01_11_frozen_sequence_candidate.json'
                data=json.loads(path.read_text());data['changed_top1_windows']=777;path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):runner.run(root,'P01_11','audit')
    def test_31_gt_blocked_before_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):runner.run(Path(d),'P01_11','posthoc')
    def test_32_protected_previous(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);q=root/'outputs/v090_epic_highlights/untouched';q.parent.mkdir(parents=True);q.write_bytes(b'fixed')
            with patch.object(runner,'source',return_value=(fixture(),'a'*64)):
                runner.run(root,'P01_11','model-only')
            self.assertEqual(q.read_bytes(),b'fixed')

class CrossVideoTests(unittest.TestCase):
    def test_33_protocol_valid(self):self.assertEqual(len(validate_locked_protocol(protocol())),5)
    def test_34_heldout_claim_requires_five(self):
        p=protocol();p['videos']=p['videos'][:3]
        with self.assertRaises(BenchmarkProtocolError):validate_locked_protocol(p)
    def test_35_no_inspected_video(self):
        p=protocol();p['videos'][0]['video_id']='P01_11'
        with self.assertRaises(BenchmarkProtocolError):validate_locked_protocol(p)
    def test_36_training_overlap(self):
        p=protocol();p['training_participant_ids']=['P01']
        with self.assertRaises(BenchmarkProtocolError):validate_locked_protocol(p)
    def test_37_unlocked_rejected(self):
        p=protocol();p['frozen_before_scoring']=False
        with self.assertRaises(BenchmarkProtocolError):validate_locked_protocol(p)
    def test_38_undeclared_predictions(self):
        p=protocol();p['predictions_locked_before_ground_truth']=False
        with self.assertRaises(BenchmarkProtocolError):validate_locked_protocol(p)
    def test_39_no_winner_selection(self):
        p=protocol();p['selection_rule']='BEST'
        with self.assertRaises(BenchmarkProtocolError):validate_locked_protocol(p)
    def test_40_paired_grouped_bootstrap(self):
        a=grouped_paired_summary(protocol(),metrics(),replicates=200)
        self.assertEqual(a['participant_groups'],5);self.assertFalse(a['winner_selected'])
    def test_41_reproducible_bootstrap(self):
        a=grouped_paired_summary(protocol(),metrics(),replicates=200)
        b=grouped_paired_summary(protocol(),metrics(),replicates=200)
        self.assertEqual(a,b)
    def test_42_missing_metrics(self):
        a=metrics();del a[0]['methods'][CANDIDATE]
        with self.assertRaises(BenchmarkProtocolError):grouped_paired_summary(protocol(),a,replicates=200)
    def test_43_nan_metric(self):
        a=metrics();a[0]['methods'][BASELINE]['internal_map']=float('nan')
        with self.assertRaises(BenchmarkProtocolError):grouped_paired_summary(protocol(),a,replicates=200)
    def test_44_duplicate_group(self):
        p=protocol();p['videos'][4]['video_id']='P01_02';p['videos'][4]['participant_id']='P01'
        with self.assertRaises(BenchmarkProtocolError):validate_locked_protocol(p)
    def test_45_no_synthetic_ci_one_video(self):
        f=fixture();s=supervised_profile(f,frozen_sequence_candidate(f),groundtruth())
        self.assertIsNone(s['uncertainty']['valid_cross_video_confidence_interval'])

if __name__=='__main__':unittest.main()
