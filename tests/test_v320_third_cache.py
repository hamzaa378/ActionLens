import tempfile,unittest,sys,copy
from pathlib import Path
from unittest.mock import patch,Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import third_cache_v320 as s
from actionlens.epic_actions import Action
from actionlens.training_cohort_v160 import CohortError,write_report,file_digest,read_json

class ThirdCacheTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name).resolve()
        self.e={'video_id':'P10_01','participant_id':'P10','role':'additional_train','duration':3.2,'width':16,'height':16}
        media=s.cache.acq.paths(self.root,self.e);media.parent.mkdir(parents=True);media.write_bytes(b'media');self.e['media_sha256']=file_digest(media)
        for rel in (s.CHECKPOINT_REL,s.ANNOTATION_REL):
            p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
        self.plan={'status':'CLASS_CACHE_PLAN_FROZEN','videos':[self.e],'checkpoint_sha256':file_digest(self.root/s.CHECKPOINT_REL),'train_coverage_sha256':'cov'}
        self.prob=[1/97]*97+[1/300]*300
        self.roles={'P10_01':'additional_train','P15_08':'new_development'}
    def predict(self,a,b):return self.prob[:]
    def collect(self):return s.cache.collect(self.root,self.plan,self.e,self.predict,directory=s.DIR)
    def test_namespace_isolated(self):
        self.collect();self.assertTrue(s.cache.target(self.root,self.e,s.DIR).exists());self.assertFalse(s.cache.target(self.root,self.e).exists())
    def test_complete(self):self.collect();self.assertEqual(s.audit(self.root,self.plan)['status'],s.COMPLETE)
    def test_missing(self):self.assertEqual(s.audit(self.root,self.plan)['missing'],['P10_01'])
    def test_invalid(self):
        self.collect();p=s.cache.target(self.root,self.e,s.DIR);r=read_json(p);r['records_sha256']='wrong';write_report(p,r);self.assertEqual(s.audit(self.root,self.plan)['status'],s.INCOMPLETE)
    def test_resume(self):
        result=self.collect();p=s.cache.target(self.root,self.e,s.DIR);p.unlink();write_report(p.with_suffix('.partial.json'),s.cache.envelope(self.plan,self.e,result['records'][:2],0.));predict=Mock(side_effect=self.predict);r=s.cache.collect(self.root,self.plan,self.e,predict,directory=s.DIR);self.assertEqual(r['records'],result['records']);self.assertEqual(predict.call_count,2)
    def test_skip(self):
        self.collect();p=Mock(side_effect=AssertionError);s.cache.collect(self.root,self.plan,self.e,p,directory=s.DIR);p.assert_not_called()
    def test_media_mutation(self):
        s.cache.acq.paths(self.root,self.e).write_bytes(b'changed');self.assertRaises(CohortError,self.collect)
    def test_coverage_train_only(self):
        a=[Action('P10_01','a',0.,1.,'v','n',1,2),Action('P10_01','b',1.,4.,'v','n',1,3),Action('P10_01','c',4.,9.,'v','n',2,3)]
        with patch.object(s.prior,'read_actions',return_value=a) as reader:
            r=s.prior.coverage(self.root,self.roles);reader.assert_called_once_with(self.root/s.ANNOTATION_REL,'P10_01')
        self.assertEqual(r['annotations'],3);self.assertEqual(r['unique_pairs'],3);self.assertEqual(r['unique_verbs'],2);self.assertEqual(r['duration_strata'],{'lt_2s':1,'2_to_4s':1,'gt_4s':1});self.assertFalse(r['development_labels_scored'])
    def test_invalid_class(self):
        with patch.object(s.prior,'read_actions',return_value=[Action('P10_01','a',0.,1.,'v','n',97,2)]):self.assertRaises(CohortError,s.prior.coverage,self.root,self.roles)
    def test_empty_annotations(self):
        with patch.object(s.prior,'read_actions',return_value=[]):self.assertRaises(CohortError,s.prior.coverage,self.root,self.roles)
    def test_freeze(self):
        with patch.object(s,'make_plan',return_value=(self.plan,{'status':'cov'})):self.assertEqual(s.freeze(self.root),s.freeze(self.root))
        with patch.object(s,'make_plan',return_value=(self.plan,{'status':'tampered'})):self.assertRaises(CohortError,s.freeze,self.root)
    def test_incomplete_media_receipt(self):
        write_report(self.root/s.batch.PLAN,{'count':5});write_report(self.root/s.batch.REPORT,{'status':'CLASS_BATCH_INCOMPLETE'})
        with patch.object(s.batch,'freeze',return_value={'fingerprint':'p','count':5}):self.assertRaises(CohortError,s.make_plan,self.root)
    def test_overlap(self):
        row={'participant_id':'P10','video_id':'P10_01','role':'additional_train'}
        write_report(self.root/s.second.PLAN,{})
        with patch.object(s.prior,'roles_for',return_value={'P10_02':'additional_train'}):self.assertRaises(CohortError,s.roles_for,self.root,{'videos':[row]})
    def test_development_rejected(self):
        row={'participant_id':'P22','video_id':'P22_103','role':'new_development'}
        write_report(self.root/s.second.PLAN,{})
        with patch.object(s.prior,'roles_for',return_value={'P10_02':'additional_train'}):self.assertRaises(CohortError,s.roles_for,self.root,{'videos':[row]})
    def test_roles_append(self):
        row={'participant_id':'P22','video_id':'P22_103','role':'additional_train'}
        write_report(self.root/s.second.PLAN,{})
        with patch.object(s.prior,'roles_for',return_value=self.roles):
            self.assertEqual(s.roles_for(self.root,{'videos':[row]}),{**self.roles,'P22_103':'additional_train'})
    def test_skip_batch(self):
        self.collect()
        with patch.object(s,'freeze',return_value=self.plan),patch.object(s.cache,'native_predictor',side_effect=AssertionError):self.assertEqual(s.run(self.root,'run')['status'],s.COMPLETE)
    def test_unattended_batch(self):
        with patch.object(s,'freeze',return_value=self.plan),patch.object(s.cache,'native_predictor',return_value=lambda e:self.predict) as load:
            r=s.run(self.root,'run');self.assertEqual(r['status'],s.COMPLETE);load.assert_called_once();self.assertFalse(r['labels_scored'])
    def test_incomplete_batch_failure(self):
        with patch.object(s,'freeze',return_value=self.plan),patch.object(s.cache,'native_predictor',side_effect=RuntimeError('CUDA unavailable')):
            r=s.run(self.root,'run');self.assertEqual(r['status'],s.INCOMPLETE);self.assertEqual(len(r['run_failures']),1)
    def test_lock(self):
        with s.cache.acq.run_lock(self.root):self.assertRaises(CohortError,s.run,self.root,'audit')
    def test_plan_positive(self):
        row=dict(self.e,annotated_end_seconds=180.);rows=[dict(row,video_id=f'P{i}_01',participant_id=f'P{i}') for i in (10,13,14)]
        p={'count':3,'fingerprint':'p','source_train_sha256':'ann','videos':rows};write_report(self.root/s.batch.PLAN,{'count':3})
        receipts=[{'video_id':r['video_id'],'sha256':'x','status':'MD5_AND_FFPROBE_VERIFIED','video':{'duration_seconds':200.,'width':16,'height':16}} for r in rows]
        write_report(self.root/s.batch.REPORT,{'status':'ALL_CLASS_BATCH_MEDIA_VERIFIED','plan_fingerprint':'p','failures':[],'requested':3,'verified':receipts})
        roles={r['video_id']:'additional_train' for r in rows}
        with patch.object(s.batch,'freeze',return_value=p),patch.object(s,'training_catalog',return_value={'videos':roles,'training_metadata_sha256':'ann'}),patch.object(s,'roles_for',return_value=roles),patch.object(s,'file_digest',return_value=s.cache.EXPECTED_CHECKPOINT),patch.object(s.shutil,'which',return_value='ffprobe'),patch.object(s.cache.acq,'media_receipt',side_effect=receipts),patch.object(s.prior,'coverage',return_value={'status':'cov'}),patch.object(s,'check_projection'):
            plan,cov=s.make_plan(self.root);self.assertEqual(len(plan['videos']),3);self.assertEqual(plan['videos'][0]['anchors'],200);self.assertFalse(plan['development_labels_scored'])
    def test_projection(self):
        cov={'annotations':2,'per_video':{'P22_103':{'annotations':2}}}
        p={'projected_training_annotations':2,'projected_coverage':{},'videos':[{'video_id':'P22_103','annotation_count':2}]}
        for kind in s.batch.KINDS:
            cov[kind]={'x':2};p['projected_coverage'][kind]={'represented':1,'singleton':0,'under_five':1}
        s.check_projection(p,cov)
        bad=copy.deepcopy(p);bad['projected_coverage']['verb_counts']['singleton']=1
        self.assertRaises(CohortError,s.check_projection,bad,cov)
        bad=copy.deepcopy(p);bad['projected_training_annotations']=3
        self.assertRaises(CohortError,s.check_projection,bad,cov)
        bad=copy.deepcopy(p);bad['videos'][0]['annotation_count']=1
        self.assertRaises(CohortError,s.check_projection,bad,cov)
    def test_low_space(self):
        with patch.object(s,'freeze',return_value=self.plan),patch.object(s.shutil,'disk_usage',return_value=Mock(free=0)),patch.object(s.cache,'native_predictor',side_effect=AssertionError):
            self.assertEqual(s.run(self.root,'run')['status'],s.INCOMPLETE)
if __name__=='__main__':unittest.main()
