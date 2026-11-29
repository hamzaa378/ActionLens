import sys,unittest,tempfile,copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens import adaptive_spatial_v350 as a
from actionlens import spatial_recognition_v340 as s
from actionlens.training_cohort_v160 import CohortError

def prob(v,n,uncertain=False):
    x=[0.]*397;x[v]=1.;x[97+n]=.53 if uncertain else 1.
    if uncertain:x[97+(n+1)%300]=.47
    return x

def views(uncertain=True):
    return {'center':[prob(2,3,uncertain)]*3,**{k:[prob(2,4)]*3 for k in s.VIEWS[1:]}}

def gt(vid,v=2,n=4):return [SimpleNamespace(video_id=vid,start=0.,end=4.,verb_class=v,noun_class=n)]
def rows():return a.rows_for('P22_103','P22',[{'interval':[0,4],'views':views()}],gt('P22_103'))+a.rows_for('P30_101','P30',[{'interval':[0,4],'views':views(False)}],gt('P30_101',2,3))

class AdaptiveTests(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(a.entropy(np.ones(4)/4),1.);self.assertEqual(a.entropy(np.array([1.,0.])),0.)
    def test_margin(self):self.assertAlmostEqual(a.margin(np.array([.5,.3,.2])),.2)
    def test_baseline_exact(self):
        p,_=a.decide(views());self.assertEqual(p[a.BASE]['top5'],s.top_policies(views())[a.BASE])
    def test_controls_exact(self):
        p,_=a.decide(views());ref=s.top_policies(views());self.assertEqual(p['always_noun']['top5'],ref['noun_spatial_long70']);self.assertEqual(p['always_multiscale']['top5'],ref['multiscale_long70'])
    def test_uncertain_switch(self):
        p,f=a.decide(views());self.assertTrue(p['noun_margin10']['switched']);self.assertEqual(a.pair(p['noun_margin10']['top5'][0]),(2,4));self.assertEqual(f['noun_disagreement'],3)
    def test_confident_stays(self):
        p,_=a.decide(views(False));self.assertFalse(p['noun_margin10']['extra_views_requested']);self.assertFalse(p['noun_margin10']['switched'])
    def test_consensus_required(self):
        v=views();v['side_b']=[prob(2,8)]*3;v['zoom']=[prob(2,9)]*3;p,_=a.decide(v);self.assertFalse(p['noun_margin10']['switched'])
    def test_noun_preserves_verb(self):
        p,_=a.decide(views());self.assertEqual(p['noun_margin10']['top5'][0]['verb_class'],p[a.BASE]['top5'][0]['verb_class'])
    def test_annotations_do_not_route(self):
        r=rows()[0];t=a.rows_for('P22_103','P22',[{'interval':[0,4],'views':views()}],gt('P22_103',8,9))[0];self.assertEqual(r['predictions'],t['predictions']);self.assertNotEqual(r['truth'],t['truth'])
    def test_bad_prob(self):
        v=views();v['center'][0][0]=5
        with self.assertRaises(ValueError):a.decide(v)
    def test_bad_participant(self):
        with self.assertRaises(CohortError):a.rows_for('P22_103','P30',[{'interval':[0,4],'views':views()}],gt('P22_103'))
    def test_bad_label(self):
        with self.assertRaises(CohortError):a.rows_for('P22_103','P22',[{'interval':[0,4],'views':views()}],gt('P30_101'))
    def test_paired_counts(self):
        r=rows();m=a.stats(r,'noun_margin10');self.assertEqual((m['eligible'],m['correct'],m['corrected'],m['introduced'],m['net_correct']),(2,2,1,0,1));self.assertEqual(m['estimated_forwards'],15)
    def test_empty_support(self):self.assertIsNone(a.stats([],a.BASE)['agreement'])
    def test_skipped(self):
        r=rows();r[0]['truth']=None;r[0]['alignment']='unannotated';m=a.stats(r,a.BASE);self.assertEqual((m['eligible'],m['unannotated'],m['anchors']),(1,1,2))
    def test_reliability(self):
        m=a.stats(rows(),a.BASE);self.assertEqual(sum(x['n'] for x in m['confidence_bins']),2);self.assertTrue(0<=m['ece_10']<=1)
    def test_lopo_conservative(self):
        result=a.lopo(rows());self.assertEqual(result['net_correct'],0);self.assertTrue(all(x['selected_policy']==a.BASE for x in result['folds']))
    def test_lopo_disjoint_group(self):
        r=rows();r.extend([dict(r[0],anchor=1),dict(r[0],anchor=2)]);folds=a.lopo(r)['folds'];self.assertEqual(folds[0]['selected_policy'],a.BASE);self.assertNotEqual(folds[1]['selected_policy'],a.BASE)
    def test_atlas(self):
        cls,err=a.atlas(rows());self.assertTrue(any(x['kind']=='noun' and x['truth']==4 and x['predicted']==3 for x in err));self.assertEqual(sum(x['support'] for x in cls if x['kind']=='pair'),2)
    def test_duplicate(self):
        r=rows();r.append(r[0]);
        with self.assertRaises(CohortError):a.analyze(r)
    def test_report(self):
        r=a.analyze(rows());self.assertFalse(r['automatic_promotion']);self.assertEqual(len(r['policies']),9);self.assertEqual(len(r['spatial_disagreement']),108);self.assertIn('Stage B',a.render(r));self.assertEqual(len(r['confidence_features']),30)
    def test_local_timeline(self):
        page=a.timeline(rows());self.assertIn('Sparse prediction review',page);self.assertIn('Switched only',page);self.assertIn('P22_103',page);self.assertNotIn('"truth"',page)
    def test_invalid_mode(self):
        with self.assertRaises(CohortError):a.run(Path('.'),'delete')
    def test_run_audit_immutable(self):
        import json
        from actionlens.training_cohort_v160 import write_report,file_digest,ANNOTATION_REL
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();p=root/ANNOTATION_REL;p.parent.mkdir(parents=True);p.write_text('training fixture')
            write_report(root/s.PLAN,{'annotation_sha256':file_digest(p)});prior={'synthetic':True};write_report(root/s.RESULT,prior)
            with patch.object(s,'run',return_value=prior),patch.object(a,'evidence',return_value=(rows(),{})):
                first=a.run(root,'run');self.assertEqual(a.run(root,'audit'),first)
                target=root/a.DIR;self.assertTrue((target/'publication_aggregate.json').is_file());pub=json.loads((target/'publication_aggregate.json').read_text());self.assertNotIn('participant_comparison',pub);self.assertNotIn('folds',pub['lopo']);self.assertNotIn('P22_103',(target/'publication_aggregate.json').read_text())
                (target/'policies.csv').write_text('tampered')
                with self.assertRaises(CohortError):a.run(root,'audit')
if __name__=='__main__':unittest.main()
