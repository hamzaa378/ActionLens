import sys,tempfile,unittest,copy
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens import second_evaluation_v300 as v
from actionlens.epic_actions import Action
from actionlens.training_cohort_v160 import CohortError,write_report,canonical_sha,read_json

class SecondEvalTests(unittest.TestCase):
    def setUp(self):
        self.p={'videos':[{'video_id':k,'participant_id':k.split('_')[0],'role':r,'duration':5.1,'media_sha256':'a'} for k,r in v.ROLES.items()], 'all_roles':v.ROLES}
        p=[0.]*397;p[1]=1.;p[100]=1.
        self.rows=[{'interval':list(i),'probabilities':[p[:],p[:],p[:]]} for i in v.fixed.dense.grid(5.1,1.)]
        self.cov={'annotations':3,'verb_counts':{'0':2,'1':1},'noun_counts':{'3':3},'pair_counts':{'0:3':2,'1:3':1}}
    def test_roles(self):v.check_roles(self.p)
    def test_role_mutation(self):
        self.p['videos'][0]['role']='new_development';self.assertRaises(CohortError,v.check_roles,self.p)
    def test_missing(self):self.p['videos'].pop();self.assertRaises(CohortError,v.check_roles,self.p)
    def test_duplicate(self):self.p['videos'][0]=self.p['videos'][1];self.assertRaises(CohortError,v.check_roles,self.p)
    def test_participant(self):self.p['videos'][0]['participant_id']='P11';self.assertRaises(CohortError,v.check_roles,self.p)
    def test_coverage(self):
        r=v.coverage_diagnostics(self.cov);self.assertEqual(r['verb_counts'],{'represented':2,'singleton':1,'under_five':2,'missing':95});self.assertIsNone(r['pair_counts']['missing'])
    def test_bad_counts(self):self.cov['verb_counts']['0']=0;self.assertRaises(CohortError,v.coverage_diagnostics,self.cov)
    def test_bad_total(self):self.cov['annotations']=4;self.assertRaises(CohortError,v.coverage_diagnostics,self.cov)
    def test_aggregate(self):
        per={e['video_id']:v.fixed.score(self.rows,e,[Action(e['video_id'],'n',0.,5.1,'take','cup',1,3)]) for e in self.p['videos']}
        a=v.fixed.aggregate(per,v.ROLES);self.assertEqual(a['additional_train']['policies']['original_coarse']['shared_correct'],9);self.assertEqual(a['new_development']['policies']['original_coarse']['shared_correct'],6)
    def test_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.object(v,'make_plan',return_value={'a':1}):v.freeze(root);v.freeze(root)
            with patch.object(v,'make_plan',return_value={'a':2}):self.assertRaises(CohortError,v.freeze,root)
    def test_incomplete_audit(self):
        with patch.object(v.second,'freeze',return_value=self.p),patch.object(v.second,'audit',return_value={'status':v.second.INCOMPLETE}):self.assertRaises(CohortError,v.make_plan,Path('.'))
    def test_run_and_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan={'cache_sha256':{},'train_coverage_sha256':canonical_sha(self.cov)}
            for e in self.p['videos']:
                path=v.second.cache.target(root,e,v.second.DIR);write_report(path,v.second.cache.envelope(self.p,e,self.rows,1));plan['cache_sha256'][e['video_id']]=v.file_digest(path)
            write_report(root/v.second.PLAN,self.p);write_report(root/v.second.COVERAGE,self.cov)
            def gt(path,vid):return [Action(vid,'n',0.,5.1,'take','cup',1,3)]
            with patch.object(v,'make_plan',return_value=plan),patch.object(v,'read_actions',side_effect=gt):
                r=v.run(root,'run');self.assertEqual(r,v.run(root,'audit'));self.assertEqual(len(r['per_video']),5);self.assertFalse(r['selection_performed']);self.assertFalse((root/v.fixed.RESULT).exists())
                changed=copy.deepcopy(r);changed['status']='tampered';write_report(root/v.RESULT,changed);self.assertRaises(CohortError,v.run,root,'audit')
    def test_invalid_mode(self):self.assertRaises(CohortError,v.run,Path('.'),'fit')
if __name__=='__main__':unittest.main()
