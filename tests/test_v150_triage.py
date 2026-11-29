"""V0.15 error accounting and evidence integrity."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens.recognition_triage_v150 import triage,dashboard,TriageError
import recognition_triage_v150 as runner

BASE=Path('/mnt/data')

def fixtures():
    # Test fixtures are synthesized so the distributed release has no hardcoded
    # dependency on any evaluation JSON from the developer's environment.
    m={'release':'0.14.0','video_id':'P01_11','source_model_report_sha256':'a'*64}
    e={'release':'0.14.0','video_id':'P01_11','source_model_report_sha256':'a'*64,
       'eligible_midpoint_windows':10,'recognition_error_attribution':{'both correct':3,
        'wrong noun only':2,'wrong verb only':2,'both verb and noun wrong':3},
       'top5_pair_recoverable_wrong_top1':4,'unrecoverable_outside_top5':3,
       'frozen_candidate_recognition':{'original_correct':3,'candidate_correct':2,
          'corrected_original_errors':0,'introduced_new_errors':1},
       'temporal_detection':{'baseline':{'internal_map':.22},'frozen_candidate':{'internal_map':.18}},
       'reliability':{'ten_bin_empirical_score_gap_ece':.13,'top1_binary_correctness_brier':.18}}
    t={'release':'0.13.0','video_id':'P01_11','methods':{'V080_STRIDE_DERIVED_EVENTS':{'thresholds':[
       {'tiou':.3,'false_positives':5,'false_positive_reasons':{
        'wrong_pair_overlapping_annotated_action':3,'same_pair_boundary_or_overlap_error':1,'no_annotated_temporal_overlap':1}}]}}}
    return m,e,t

class TriageTests(unittest.TestCase):
    def test_01_correct_counts(self):
        r=triage(*fixtures());self.assertEqual(r['original_wrong'],7)
        self.assertEqual(r['wrong_top1_recoverable_in_top5'],4)
    def test_02_oracle_upper_bound(self):self.assertEqual(triage(*fixtures())['top5_recovery_oracle_upper_bound_if_all_recovered'],.7)
    def test_03_no_winner(self):self.assertTrue(triage(*fixtures())['frozen_decoder']['not_promoted'])
    def test_04_wrong_video_rejected(self):
        a,b,c=fixtures();b['video_id']='BAD'
        with self.assertRaises(TriageError):triage(a,b,c)
    def test_05_source_sha_mismatch(self):
        a,b,c=fixtures();b['source_model_report_sha256']='b'*64
        with self.assertRaises(TriageError):triage(a,b,c)
    def test_06_invalid_error_total(self):
        a,b,c=fixtures();b['eligible_midpoint_windows']=11
        with self.assertRaises(TriageError):triage(a,b,c)
    def test_07_invalid_top5_account(self):
        a,b,c=fixtures();b['unrecoverable_outside_top5']=2
        with self.assertRaises(TriageError):triage(a,b,c)
    def test_08_invalid_frozen_account(self):
        a,b,c=fixtures();b['frozen_candidate_recognition']['candidate_correct']=10
        with self.assertRaises(TriageError):triage(a,b,c)
    def test_09_invalid_temporal_fp(self):
        a,b,c=fixtures();c['methods']['V080_STRIDE_DERIVED_EVENTS']['thresholds'][0]['false_positives']=7
        with self.assertRaises(TriageError):triage(a,b,c)
    def test_10_dashboard_is_reproducible(self):
        h=dashboard(triage(*fixtures()));self.assertIn('P01_11',h)
        self.assertIn('Recognition improvement opportunity',h)
    def test_11_no_official_score_claim(self):
        r=triage(*fixtures());self.assertFalse(r['heldout_evidence'])
    def test_12_no_programmatic_promotion(self):
        r=triage(*fixtures());self.assertEqual(r['selection_rule'],'NO_P01_11_MODEL_SELECTION')

if __name__=='__main__':unittest.main()
