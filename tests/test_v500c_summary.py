import unittest,sys,tempfile,math
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import summary_v500c as v,review_v500c as r
from actionlens.training_cohort_v160 import write_report,read_json

def fixture(d=41.27):
    n=len(v.grid(d,1.));p={'labels':[300*(i//3%4)+i//5%7 for i in range(n)],'confidence':[.3+.6*(i%7)/6 for i in range(n)]};return v.timeline(d,p,p)
class TestSummary(unittest.TestCase):
    def test_partition(self):
        x=fixture();self.assertEqual(x[0][0],0);self.assertEqual(x[-1][1],41.27);self.assertTrue(all(a[1]==b[0] for a,b in zip(x,x[1:])))
    def test_exact(self):
        for d in (1.0,3.25,41.27,82.123):
            for mode in ('uniform','confidence','semantic','continuity','consensus'):v.validate(v.select(fixture(d),d,mode),d,d*.15)
    def test_repeatable(self):self.assertEqual(v.select(fixture(),41.27,'semantic'),v.select(fixture(),41.27,'semantic'))
    def test_events(self):self.assertEqual(v.events([(0,1,5,.8,1),(1,2,5,.8,1),(2,3,305,.7,1)]),[(0,2,5),(2,3,305)])
    def test_episode(self):self.assertEqual(v.object_episodes([(0,1,5,.8,1),(1,2,305,.8,1)])[0]['action_count'],2)
    def test_merge(self):self.assertEqual(v.merge([(2,3),(0,1),(1,2)]),[(0,3)])
    def test_reject_overlap(self):
        with self.assertRaises(ValueError):v.merge([(0,2),(1,3)])
    def test_reject_budget(self):
        with self.assertRaises(ValueError):v.validate([(0,1)],4,.6)
    def test_invalid_conf(self):
        p={'labels':[0]*2,'confidence':[math.nan]*2}
        with self.assertRaises(ValueError):v.timeline(2,p,p)
    def test_complete_metric(self):
        x=[(0,1,0,.8,1),(1,2,0,.8,1),(2,3,301,.7,1)];m=v.metrics(x,[(0,2)],3);self.assertEqual(m['predicted_events_fully_covered'],1);self.assertEqual(m['cuts_inside_predicted_events'],0)
    def test_cut_metric(self):self.assertEqual(v.metrics([(0,2,0,.5,1)],[(.2,1)],2)['cuts_inside_predicted_events'],2)
    def test_no_gt_planning(self):
        x=fixture();s=v.select(x,41.27,'continuity');self.assertEqual(s,v.select(x,41.27,'continuity'))
    def test_score_annotations(self):
        d=20.;x=fixture(d);s=[(0,3)];p={'videos':{'test':{'duration':d,'plans':{'uniform':{'segments':[dict(start=0,end=3)],**v.metrics(x,s,d)}}}}};a=v.aggregate(p,{'test':[SimpleNamespace(start=0,end=2),SimpleNamespace(start=4,end=6)]})['aggregate']['uniform'];self.assertEqual(a['annotations_half_covered'],1);self.assertEqual(a['mean_annotation_duration_coverage'],.5)
    def test_review_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);plan={'videos':{'P30_101':{'duration':20.,'plans':{k:{'segments':[dict(start=0,end=3)]} for k in r.POLICIES}}}};r.pack(plan,'P30_101',p/'review');m=read_json(p/'review/private_mapping.json');d=m['data'];ratings={k:{x:4 for x in r.DIMS} for k in d['variants']};a={k:d[k] for k in ('schema','review_id','plan_sha256','video_id')};a.update(source_duration=20.,ratings=ratings);write_report(p/'ratings.json',a);z=r.collect(p/'review',p/'ratings.json',p/'out.json');self.assertEqual(set(z['ratings']),set(r.POLICIES));self.assertFalse(z['source_identity_verified']);a['review_id']='wrong';write_report(p/'ratings.json',a)
            with self.assertRaises(ValueError):r.collect(p/'review',p/'ratings.json',p/'bad.json')
if __name__=='__main__':unittest.main()
