import unittest,sys,copy
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
for name in ('src','scripts','tests'):sys.path.insert(0,str(ROOT/name))
from actionlens.temporal_context_v200 import *
from actionlens.epic_actions import Action
from run_epic_tsm_v080 import segments_from_windows
from test_v180_model_improvement import Fixture
from actionlens.training_cohort_v160 import write_report


def row(i=0,first=(0,0),score=.5):
    top=[{'verb_class':first[0],'noun_class':first[1],'confidence':score}]+[{'verb_class':4,'noun_class':j,'confidence':.05} for j in range(4)]
    return {'video_id':'P02_01','window_index':i,'window_start':i*2.,'window_end':i*2.+4.,**top[0],'top5':top}
class ContextTests(unittest.TestCase):
    def test_center2(self):self.assertEqual(centered_clip(4,8,2),(5,7))
    def test_center1(self):self.assertEqual(centered_clip(0,4,1),(1.5,2.5))
    def test_tail(self):self.assertEqual(centered_clip(10,10.5,2),(10,10.5))
    def test_invalid(self):
        for a,b,c in [(4,2,1),(0,2,0),(-1,2,1),(0,float('inf'),1)]:
            with self.assertRaises(ImprovementError):centered_clip(a,b,c)
    def test_parity(self):self.assertTrue(parity([row()],[row()])['passed'])
    def test_tolerance(self):self.assertTrue(parity([row()],[row(score=.50001)])['passed'])
    def test_score_change(self):self.assertFalse(parity([row()],[row(score=.51)])['passed'])
    def test_label_change(self):self.assertFalse(parity([row()],[row(first=(1,1))])['passed'])
    def test_coverage(self):
        with self.assertRaises(ImprovementError):parity([row()],[])
    def test_anchor_change(self):
        with self.assertRaises(ImprovementError):parity([row()],[row(1)])
    def test_path_reject_dev(self):
        with self.assertRaises(ImprovementError):result_path(ROOT,'P05')
    def test_path_reject_p01(self):
        with self.assertRaises(ImprovementError):result_path(ROOT,'P01')
    def test_path_components(self):self.assertEqual(result_path(ROOT,'P02').name,'context_P02.json')
    def test_metrics(self):
        base=[row(first=(1,1)),row(1)];cand=[row(),row(1,first=(1,1))]
        gt=[Action('P02_01','a',0,3,'take','cup',0,0),Action('P02_01','b',3,6,'take','cup',0,0)]
        m=metrics(base,cand,gt,6.,segments_from_windows(base,duration=6.,stride=2.))
        self.assertEqual((m['eligible'],m['corrected'],m['introduced']),(2,1,1))
        self.assertEqual(m['per_class']['pair']['0:0']['support'],2)
    def test_unannotated(self):
        base=[row(),row(1)];gt=[Action('P02_01','a',0,3,'take','cup',0,0)]
        m=metrics(base,base,gt,6.,segments_from_windows(base,duration=6.,stride=2.))
        self.assertEqual(m['skipped']['unannotated'],1)
    def test_replay_gate(self):
        report={'raw_windows':[row()], 'model':{'video_duration':4},'event_predictions':[]}
        rows={k:[row()] for k in STRATEGIES};rows['replay']=[row(first=(1,1))]
        with self.assertRaises(ImprovementError):summarize_rows(report,[],rows)
    def test_missing_strategy(self):
        with self.assertRaises(ImprovementError):summarize_rows({},[],{})
    def test_successful_summary(self):
        base=[row()];gt=[Action('P02_01','a',0,4,'take','cup',0,0)]
        report={'raw_windows':base,'model':{'video_duration':4},'event_predictions':segments_from_windows(base,duration=4.,stride=2.)}
        control,s=summarize_rows(report,gt,{k:base for k in STRATEGIES})
        self.assertTrue(control['passed']);self.assertEqual(s['replay']['delta_map'],0)
    def test_replay_map_gate(self):
        base=[row()];gt=[Action('P02_01','a',1,3,'take','cup',0,0)]
        report={'raw_windows':base,'model':{'video_duration':4},'event_predictions':[]}
        with self.assertRaises(ImprovementError):summarize_rows(report,gt,{k:base for k in STRATEGIES})
class PlanTests(Fixture):
    def test_plan_requires_complete_lopo(self):
        write_report(self.root/PREVIOUS_PLAN,{})
        with patch('actionlens.temporal_context_v200.audit_lopo_receipts',return_value={'missing':['P04']}):
            with self.assertRaises(ImprovementError):make_plan(self.root)
    def test_plan_protected_and_reproducible(self):
        write_report(self.root/PREVIOUS_PLAN,{})
        write_report(self.root/'reports/v180/tsm_head_training_plan.json',self.plan())
        with patch('actionlens.temporal_context_v200.audit_lopo_receipts',return_value={'missing':[]}):
            p=make_plan(self.root);self.assertEqual([e['participant_id'] for e in p['videos']],list(FOLDS));audit_plan(self.root,p)
            p['automatic_promotion']=True
            with self.assertRaises(ImprovementError):audit_plan(self.root,p)
if __name__=='__main__':unittest.main()
