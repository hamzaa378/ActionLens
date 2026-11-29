import sys,unittest,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for name in ('src','scripts','tests'):sys.path.insert(0,str(ROOT/name))
from actionlens.fusion_benchmark_v220 import *
from test_v210_adaptive_context import dist
from test_v200_temporal_context import row
from actionlens.epic_actions import Action
from unittest.mock import patch
import numpy as np

def metric(d=0,m=0,n=100):
    b=n//2;c=b+round(n*d)
    return dict(eligible=n,baseline_correct=b,candidate_correct=c,delta_pair=d,delta_map=m,corrected=max(c-b,0),introduced=max(b-c,0),duration_strata={'lt_2s':dict(support=n,baseline_correct=b,candidate_correct=c)})
def fixture():return {p:{k:metric() for k in POLICIES} for p in FOLDS}
class TestFusion(unittest.TestCase):
    def test_entropy_onehot(self):self.assertAlmostEqual(entropy([1.,0.,0.]),0.)
    def test_entropy_uniform(self):self.assertAlmostEqual(entropy([.25]*4),1.)
    def test_weights_sum(self):self.assertAlmostEqual(sum(entropy_weights([.1,.3,.7])),1.)
    def test_weights_equal(self):np.testing.assert_allclose(entropy_weights([.5]*3),[.55,.30,.15])
    def test_weights_confidence(self):self.assertGreater(entropy_weights([0.,1.,1.])[0],.9)
    def test_all_joint_normalized(self):
        for m in new_matrices(prior.probabilities([dist(0,0),dist(1,1),dist(2,2)])).values():self.assertAlmostEqual(m.sum(),1.)
    def test_fixed_80(self):self.assertEqual(prior.top5(new_matrices(prior.probabilities([dist(0,0),dist(1,1),dist(1,1)]))['long_80'])[0]['verb_class'],0)
    def test_disagreement_gate(self):self.assertEqual(prior.top5(new_matrices(prior.probabilities([dist(0,0),dist(1,1),dist(1,1)]))['consensus_gate'])[0]['confidence'],.75)
    def test_consensus_gate(self):self.assertEqual(prior.top5(new_matrices(prior.probabilities([dist(0,0)]*3))['consensus_gate'])[0]['confidence'],1.)
    def test_rows(self):
        rows=generate_new([row()],[[dist(0,0)]*3]);self.assertEqual(set(rows),set(NEW));self.assertEqual(rows['long_80'][0]['window_end'],row()['window_end'])
    def test_incomplete(self):
        with self.assertRaises(ImprovementError):generate_new([row()],[])
    def test_aggregate_pooled(self):self.assertEqual(aggregate([metric(.1,n=100),metric(-.1,n=200)])['pooled_delta_pair'],-.033333)
    def test_aggregate_mean(self):self.assertEqual(aggregate([metric(.1,n=100),metric(-.1,n=200)])['mean_delta_pair'],0.)
    def test_aggregate_strata(self):self.assertEqual(aggregate([metric(),metric()])['duration_strata']['lt_2s']['support'],200)
    def test_baseline_tie(self):self.assertEqual(choose({p:fixture()[p] for p in ('P02','P03')})[0],'replay')
    def test_policy_selection(self):
        f=fixture();f['P02']['long_80']=metric(.1,.01);f['P03']['long_80']=metric(.1,.01);self.assertEqual(choose({p:f[p] for p in ('P02','P03')})[0],'long_80')
    def test_no_participant_regression(self):
        f=fixture();f['P02']['long_80']=metric(.3,.01);f['P03']['long_80']=metric(-.1,.01);self.assertEqual(choose({p:f[p] for p in ('P02','P03')})[0],'replay')
    def test_no_map_regression(self):
        f=fixture();f['P02']['long_80']=metric(.1,-.01);f['P03']['long_80']=metric(.1,-.01);self.assertEqual(choose({p:f[p] for p in ('P02','P03')})[0],'replay')
    def test_heldout_not_used(self):
        f=fixture();f['P02']['long_80']=metric(.5,.3);a=lopo(f)['folds'][0];self.assertEqual(a['selected_policy'],'replay');self.assertNotIn('P02',a['fit_participants'])
    def test_extra_participant(self):
        f=fixture();f['P05']=f['P02'];self.assertRaises(ImprovementError,lopo,f)
    def test_lopo_all(self):self.assertEqual(len(lopo(fixture())['folds']),3)
    def test_invalid_fit_count(self):self.assertRaises(ImprovementError,choose,fixture())
    def test_no_confidence_evidence(self):self.assertRaises(ImprovementError,confidence_metrics,[],[])
    def test_confidence_correctness(self):
        gt=[Action('P02_01','a',0,4,'take','cup',0,0)]
        r=confidence_metrics([row(score=.5)],gt)
        self.assertEqual(r['brier'],.25);self.assertEqual(r['ece_10'],.5)
        self.assertEqual(r['risk_coverage'][0]['risk'],0.)
    def test_confidence_ties(self):
        gt=[Action('P02_01','a',0,6,'take','cup',0,0)]
        r=confidence_metrics([row(),row(1,first=(1,1))],gt)
        self.assertEqual(r['risk_coverage'][0]['accepted'],2)
        self.assertEqual(r['risk_coverage'][0]['risk'],.5)
    def test_repeat_policy_control(self):
        ps=prior.probabilities([dist(0,0),dist(1,1),dist(2,2)])
        np.testing.assert_allclose(new_matrices(ps)['long_60'],prior.blend(ps,prior.RULES['long_weighted']))
    def test_plan_tamper(self):
        with patch('actionlens.fusion_benchmark_v220.make_plan',return_value={'x':1}):
            self.assertRaises(ImprovementError,run,ROOT,{'x':2})
if __name__=='__main__':unittest.main()
