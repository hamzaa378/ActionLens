import copy,sys,unittest,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for name in ('src','scripts','tests'):sys.path.insert(0,str(ROOT/name))
from actionlens.dense_localization_v230 import *
from actionlens.epic_actions import Action
from test_v210_adaptive_context import dist
from run_epic_tsm_v080 import segments_from_windows

def records(duration,stride):
    top=predict_policies([dist(0,0)]*3)
    return [{'interval':list(a),'tops':copy.deepcopy(top)} for a in grid(duration,stride)]

def fixture():
    a=records(6.2,2.);b=records(6.2,1.);c=records(6.2,.5)
    rows=top_rows('P02_01',grid(6.2,2.),[r['tops']['replay'] for r in a]);report={'raw_windows':rows,'event_predictions':segments_from_windows(rows,duration=6.2,stride=2.)}
    return report,[Action('P02_01','a',0,6.,'take','cup',0,0)],a,b,c
class DenseTests(unittest.TestCase):
    def test_nested(self):
        for d in (1.,4.5,6.2,233.,1155.67):self.assertTrue(set(grid(d,2.))<=set(grid(d,1.))<=set(grid(d,.5)))
    def test_tail(self):self.assertEqual(grid(6.2,.5)[-1],(5.5,6.2))
    def test_legacy_grid(self):
        from actionlens.pretrained_video import bounded_windows
        self.assertEqual(grid(233.,2.),bounded_windows(233.,window=4.,stride=2.,max_windows=0))
    def test_invalid_stride(self):self.assertRaises(ImprovementError,grid,6,.25)
    def test_invalid_duration(self):
        for d in (0,math.nan,3601):self.assertRaises(ImprovementError,grid,d,1.)
    def test_long_video(self):self.assertGreater(len(grid(1155.,.5)),2000)
    def test_path(self):self.assertEqual(path_for(ROOT,'P02',.5).name,'dense_P02_500ms.json')
    def test_reject_dev(self):self.assertRaises(ImprovementError,path_for,ROOT,'P05',1.)
    def test_weights(self):
        x=predict_policies([dist(0,0),dist(1,1),dist(2,2)])
        self.assertEqual(x['long_weighted'][0]['confidence'],.6);self.assertEqual(x['short_2s'][0]['verb_class'],1)
    def test_partial_allowed(self):validate_records(records(6,1.)[:2],grid(6,1.),'P02_01',True)
    def test_incomplete_blocked(self):self.assertRaises(ImprovementError,validate_records,records(6,1.)[:2],grid(6,1.),'P02_01')
    def test_anchor_tamper(self):
        a=records(6,1.);a[1]['interval']=[1.,2.];self.assertRaises(ImprovementError,validate_records,a,grid(6,1.),'P02_01')
    def test_policy_tamper(self):
        a=records(6,1.);del a[0]['tops']['short_2s'];self.assertRaises(ImprovementError,validate_records,a,grid(6,1.),'P02_01')
    def test_exact_match(self):
        gt=[Action('P02_01','a',1,3,'take','cup',0,0)];e=[{'start':1.,'end':3.,'verb_class':0,'noun_class':0,'confidence':.9}];r=boundary_stats(gt,e);self.assertEqual(r['f1'],1.);self.assertEqual(r['matched_start_mae_seconds'],0.)
    def test_no_match(self):
        gt=[Action('P02_01','a',1,3,'take','cup',0,0)];r=boundary_stats(gt,[]);self.assertEqual(r['fn'],1);self.assertIsNone(r['matched_end_mae_seconds'])
    def test_duplicate_match(self):
        gt=[Action('P02_01','a',1,3,'take','cup',0,0)];e=[{'start':1.,'end':3.,'verb_class':0,'noun_class':0,'confidence':.9}];r=boundary_stats(gt,e*2);self.assertEqual((r['tp'],r['fp']),(1,1))
    def test_wrong_class(self):
        gt=[Action('P02_01','a',1,3,'take','cup',0,0)];e=[{'start':1.,'end':3.,'verb_class':1,'noun_class':0,'confidence':.9}];self.assertEqual(boundary_stats(gt,e)['tp'],0)
    def test_boundary_mae(self):
        gt=[Action('P02_01','a',1,3,'take','cup',0,0)];e=[{'start':1.5,'end':3.,'verb_class':0,'noun_class':0,'confidence':.9}];self.assertEqual(boundary_stats(gt,e)['matched_start_mae_seconds'],.5)
    def test_summary(self):
        report,gt,a,b,c=fixture();r=summarize({},'P02',1.,report,gt,6.2,a,b,5.);self.assertEqual(r['new_inference_anchors'],len(b)-len(a));self.assertFalse(r['automatic_promotion']);self.assertEqual(set(r['metrics']),set(POLICIES))
    def test_half_reuse(self):
        report,gt,a,b,c=fixture();r=summarize({},'P02',.5,report,gt,6.2,a,c,5.,b);self.assertEqual(r['new_inference_anchors'],len(c)-len(b))
    def test_reused_tamper(self):
        report,gt,a,b,c=fixture();b[0]['tops']=predict_policies([dist(1,1)]*3);self.assertRaises(ImprovementError,summarize,{},'P02',1.,report,gt,6.2,a,b,5.)
    def test_half_reused_tamper(self):
        report,gt,a,b,c=fixture();c[2]['tops']=predict_policies([dist(1,1)]*3);self.assertRaises(ImprovementError,summarize,{},'P02',.5,report,gt,6.2,a,c,5.,b)
    def test_runtime(self):
        report,gt,a,b,c=fixture();self.assertRaises(ImprovementError,summarize,{},'P02',1.,report,gt,6.2,a,b,-1.)
if __name__=='__main__':unittest.main()
