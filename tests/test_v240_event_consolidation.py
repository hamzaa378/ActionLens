import copy,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts','tests'):sys.path.insert(0,str(ROOT/p))
from actionlens.event_consolidation_v240 import *
from test_v230_dense_localization import fixture

def row(i,v=0,conf=.4,alt=None):
    t={'verb_class':v,'noun_class':0,'confidence':conf};return {'video_id':'P02_01','window_index':i,'window_start':float(i),'window_end':float(i+4),**t,'top5':[t]+([{'verb_class':alt,'noun_class':0,'confidence':conf*.6}] if alt is not None else [])}
class TestEvents(unittest.TestCase):
    def test_control(self):
        from run_epic_tsm_v080 import segments_from_windows
        rows=[row(0),row(1),row(2,1)];self.assertEqual(decode(rows,10,'control'),segments_from_windows(rows,duration=10,stride=1.))
    def test_floor(self):self.assertEqual(len(decode([row(0,conf=.09),row(1,1,conf=.2)],10,'floor_10')),1)
    def test_floor_exact(self):self.assertEqual(len(decode([row(0,conf=.1)],10,'floor_10')),1)
    def test_floor_empty(self):self.assertEqual(decode([row(0,conf=.09)],10,'floor_10'),[])
    def test_mean(self):self.assertAlmostEqual(decode([row(0,conf=.4),row(1,conf=.2)],10,'mean_score')[0]['confidence'],.3)
    def test_max(self):self.assertEqual(decode([row(0,conf=.4),row(1,conf=.2)],10,'control')[0]['confidence'],.4)
    def test_hysteresis_seed(self):self.assertEqual(len(decode([row(0,conf=.1),row(1,conf=.16)],10,'support_hysteresis')),1)
    def test_hysteresis_no_seed(self):self.assertEqual(decode([row(0,conf=.1)],10,'support_hysteresis'),[])
    def test_hysteresis_gap(self):self.assertEqual(len(decode([row(0),row(1,conf=.01),row(2)],10,'support_hysteresis')),2)
    def test_bridge(self):self.assertEqual(len(decode([row(0),row(1,1,alt=0),row(2)],10,'supported_bridge')),1)
    def test_bridge_no_support(self):self.assertEqual(len(decode([row(0),row(1,1),row(2)],10,'supported_bridge')),3)
    def test_bridge_no_cascade(self):self.assertEqual(pair(bridge_rows([row(0),row(1,1,alt=0),row(2,1,alt=0),row(3)])[1]),(1,0))
    def test_bridge_no_mutation(self):
        r=[row(0),row(1,1,alt=0),row(2)];orig=copy.deepcopy(r);bridge_rows(r);self.assertEqual(r,orig)
    def test_bridge_score_observed(self):self.assertEqual(bridge_rows([row(0),row(1,1,alt=0),row(2)])[1]['confidence'],.24)
    def test_bridge_endpoints(self):self.assertEqual(bridge_rows([row(0,1,alt=0),row(1)])[0]['verb_class'],1)
    def test_min_duration(self):self.assertEqual(decode([row(0)],10,'min_duration_15'),[])
    def test_min_duration_kept(self):self.assertEqual(len(decode([row(0),row(1)],10,'min_duration_15')),1)
    def test_nms_same(self):
        a={'start':1,'end':3,'verb_class':0,'noun_class':0,'confidence':.5};b=dict(a,start=1.1,confidence=.4);self.assertEqual(nms([b,a],.3),[a])
    def test_nms_distinct(self):
        a={'start':1,'end':3,'verb_class':0,'noun_class':0,'confidence':.5};b=dict(a,verb_class=1);self.assertEqual(len(nms([b,a],.3)),2)
    def test_nms_no_overlap(self):
        a={'start':1,'end':3,'verb_class':0,'noun_class':0,'confidence':.5};self.assertEqual(len(nms([a,dict(a,start=4,end=5)],.3)),2)
    def test_unknown_rule(self):self.assertRaises(ImprovementError,decode,[],10,'made_up')
    def test_empty(self):
        for k in RULES:self.assertEqual(decode([],10,k),[])
    def test_synthetic_integration(self):
        report,gt,a,b,_=fixture();prior=dense.summarize({},'P02',1.,report,gt,6.2,a,b,1.)['metrics'];r=score_video(b,'P02_01',6.2,gt,prior);self.assertEqual(len(r['short_2s']),len(RULES));self.assertEqual(aggregate({p:r for p in FOLDS})['short_2s']['control']['mean_delta_map'],0.)
    def test_historical_tamper(self):
        report,gt,a,b,_=fixture();prior=dense.summarize({},'P02',1.,report,gt,6.2,a,b,1.)['metrics'];prior['short_2s']['dense']['events']=[];self.assertRaises(ImprovementError,score_video,b,'P02_01',6.2,gt,prior)
    def test_aggregate_counts(self):
        report,gt,a,b,_=fixture();prior=dense.summarize({},'P02',1.,report,gt,6.2,a,b,1.)['metrics'];r=score_video(b,'P02_01',6.2,gt,prior);m=aggregate({p:r for p in FOLDS})['replay']['control'];self.assertEqual(m['tp'],3*r['replay']['control']['boundary']['tp']);self.assertEqual(m['fp_change'],0)
if __name__=='__main__':unittest.main()
