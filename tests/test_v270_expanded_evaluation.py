import sys,tempfile,unittest,copy
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens import expanded_evaluation_v270 as v
from actionlens.epic_actions import Action
from actionlens.training_cohort_v160 import CohortError,write_report

class ExpandedTests(unittest.TestCase):
    def setUp(self):
        self.e={'video_id':'P07_01','role':'additional_train','duration':5.1}
        self.p=[0.]*397;self.p[1]=.9;self.p[2]=.1;self.p[97+3]=.9;self.p[97+4]=.1
        self.q=self.p[:];self.q[1],self.q[2]=self.q[2],self.q[1]
        self.records=[{'interval':list(i),'probabilities':[self.p[:],self.q[:],self.q[:]]} for i in v.dense.grid(5.1,1.)]
        self.gt=[Action('P07_01','n',0.,5.1,'take','cup',1,3)]
    def test_grid(self):
        r=v.rows_by_input(self.records,self.e);self.assertEqual(len(r['original']),5);self.assertEqual(len(v.coarse_rows(r['original'],5.1)),3)
    def test_original(self):self.assertEqual(v.score(self.records,self.e,self.gt)['policies']['original_coarse']['shared_grid_recognition']['correct'],3)
    def test_short(self):self.assertEqual(v.score(self.records,self.e,self.gt)['policies']['short2_dense']['shared_grid_recognition']['correct'],0)
    def test_shared_support(self):
        x=v.score(self.records,self.e,self.gt)['policies'];self.assertEqual({y['shared_grid_recognition']['eligible'] for y in x.values()},{3})
    def test_dense_separate(self):
        x=v.score(self.records,self.e,self.gt)['policies'];self.assertIsNone(x['original_coarse']['dense_recognition']);self.assertEqual(x['original_dense']['dense_recognition']['eligible'],5)
    def test_bad_grid(self):
        self.records.pop();self.assertRaises(CohortError,v.rows_by_input,self.records,self.e)
    def test_missing_coarse(self):
        r=v.rows_by_input(self.records,self.e)['original'];self.assertRaises(CohortError,v.coarse_rows,r[1:],5.1)
    def test_bad_gt(self):self.assertRaises(CohortError,v.score,self.records,self.e,[])
    def test_wrong_video(self):self.assertRaises(CohortError,v.score,self.records,self.e,[Action('P11_01','n',0.,5.,'take','cup',1,3)])
    def test_bad_class(self):self.assertRaises(CohortError,v.score,self.records,self.e,[Action('P07_01','n',0.,5.,'take','cup',97,3)])
    def test_gt_duration(self):self.assertRaises(CohortError,v.score,self.records,self.e,[Action('P07_01','n',0.,6.,'take','cup',1,3)])
    def test_unannotated(self):
        r=v.rows_by_input(self.records,self.e)['original'];self.assertIsNone(v.recognition(r,[])['agreement'])
    def test_ambiguous(self):
        gt=self.gt+[Action('P07_01','n2',0.,5.1,'put','cup',2,3)];r=v.rows_by_input(self.records,self.e)['original'];self.assertEqual(v.recognition(r,gt)['skipped']['ambiguous_gt'],5)
    def test_duration_strata(self):
        r=v.rows_by_input(self.records,self.e)['original'];self.assertEqual(v.recognition(r,self.gt)['duration_strata']['gt_4s']['correct'],5)
    def test_event_control(self):
        s=v.score(self.records,self.e,self.gt)['policies'];self.assertEqual(s['original_coarse']['boundary']['tp'],1);self.assertEqual(s['original_coarse']['boundary']['fn'],0)
    def test_roles(self):
        s=v.score(self.records,self.e,self.gt);per={k:dict(s,role=r) for k,r in v.ROLES.items()};a=v.aggregate(per);self.assertEqual(a['additional_train']['policies']['original_coarse']['shared_correct'],9);self.assertEqual(a['new_development']['policies']['original_coarse']['shared_correct'],6)
    def test_missing_role(self):self.assertRaises(CohortError,v.aggregate,{})
    def test_freeze_reject_change(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.object(v,'make_plan',return_value={'a':1}):v.freeze(root);v.freeze(root)
            with patch.object(v,'make_plan',return_value={'a':2}):self.assertRaises(CohortError,v.freeze,root)
    def test_role_change_rejected(self):
        with patch.object(v.cache,'freeze',return_value={'videos':[self.e]}):self.assertRaises(CohortError,v.make_plan,Path('.'))
    def test_end_to_end_mocked_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan={'cache_sha256':{}};p={'videos':[]}
            for vid,role in v.ROLES.items():
                e=dict(self.e,video_id=vid,role=role,media_sha256='a');p['videos'].append(e)
                path=v.cache.target(root,e);write_report(path,v.cache.envelope({},e,self.records,1))
                plan['cache_sha256'][vid]=v.file_digest(path)
            # The plan and cache structural checks have dedicated tests in v260.
            write_report(root/v.cache.PLAN,p)
            def gt(path,vid):return [Action(vid,'n',0.,5.1,'take','cup',1,3)]
            with patch.object(v,'make_plan',return_value=plan),patch.object(v.cache,'validate',return_value=self.records),patch.object(v,'read_actions',side_effect=gt):
                a=v.run(root,'run');b=v.run(root,'audit');self.assertEqual(a,b);self.assertFalse(a['selection_performed']);self.assertEqual(len(a['per_video']),5)
                changed=copy.deepcopy(a);changed['status']='tampered';write_report(root/v.RESULT,changed);self.assertRaises(CohortError,v.run,root,'audit')

if __name__=='__main__':unittest.main()
