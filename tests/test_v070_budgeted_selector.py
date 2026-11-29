from __future__ import annotations
import unittest
from actionlens.budgeted_selector_v070 import select_diverse_generic,candidate_windows,DiverseSelectionError


def sample(duration=20, *, complete=True):
    rows=[]
    for i in range(0,duration,2):
        rows.append({'start':float(i),'end':float(min(i+4,duration)),
                     'top1_label':'washing dishes' if i<12 else ('cutting vegetables' if i<16 else 'walking'),
                     'top1_confidence':.85 if i<12 else .65})
    return {'label_space':'KINETICS_400_NOT_EPIC_VERB_NOUN',
            'status':'GENERIC_PRETRAINED_VIDEO_INFERENCE_NOT_CHALLENGE_READY',
            'duration_seconds':float(duration),'full_video_processed':complete,'predictions':rows}

class SelectionTests(unittest.TestCase):
    def test_fills_budget_when_enough_candidates(self):
        result=select_diverse_generic(sample())
        self.assertAlmostEqual(result['selected_seconds'],3.,places=3)
        self.assertLessEqual(result['selected_seconds'],result['budget_seconds'])
    def test_quarters(self):
        result=select_diverse_generic(sample(100))
        self.assertLessEqual(result['selected_seconds'],15.0002)
        self.assertGreaterEqual(len(result['debug']['temporal_quarter_histogram']),4)
    def test_deterministic(self):
        self.assertEqual(select_diverse_generic(sample()),select_diverse_generic(sample()))
    def test_no_overlaps(self):
        rows=select_diverse_generic(sample(60))['highlights']
        self.assertTrue(all(a['end']<=b['start']+1e-5 for a,b in zip(rows,rows[1:])))
    def test_partial_rejected(self):
        with self.assertRaises(DiverseSelectionError):select_diverse_generic(sample(20,complete=False))
    def test_partial_debug_allowed(self):
        self.assertTrue(select_diverse_generic(sample(20,complete=False),allow_partial_debug=True)['highlights'])
    def test_generic_only(self):
        inp=sample();inp['label_space']='EPIC_100_VERB_NOUN'
        with self.assertRaises(DiverseSelectionError):select_diverse_generic(inp)
    def test_nan_rejected(self):
        inp=sample();inp['predictions'][3]['top1_confidence']=float('nan')
        with self.assertRaises(DiverseSelectionError):select_diverse_generic(inp)
    def test_duplicate_start_rejected(self):
        inp=sample();inp['predictions'][3]['start']=inp['predictions'][2]['start']
        with self.assertRaises(DiverseSelectionError):select_diverse_generic(inp)
    def test_short_and_empty_rejected(self):
        inp=sample();inp['predictions']=[]
        with self.assertRaises(DiverseSelectionError):select_diverse_generic(inp)
    def test_wrong_weights(self):
        with self.assertRaises(DiverseSelectionError):select_diverse_generic(sample(),confidence_weight=.3)
    def test_zero_duration_rejected(self):
        inp=sample();inp['duration_seconds']=0
        with self.assertRaises(DiverseSelectionError):candidate_windows(inp)
    def test_no_gt_predictions_in_output(self):
        inp=sample();inp['ground_truth']=[{'secret':'unused'}]
        output=select_diverse_generic(inp)
        self.assertNotIn('ground_truth',str(output))
    def test_selected_score_bounded(self):
        vals=[x['importance'] for x in select_diverse_generic(sample())['highlights']]
        self.assertTrue(all(0<=v<=1 for v in vals))

if __name__=='__main__':unittest.main()
