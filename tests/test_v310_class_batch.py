import sys,tempfile,unittest
from pathlib import Path
from collections import Counter
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import class_batch_v310 as b
from actionlens.training_cohort_v160 import CohortError,read_json

class ClassBatchTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name).resolve()
        self.meta={'md5.csv':'hash'};self.cov={k:{'0':10} for k in b.KINDS}
        self.inv={f'P{i}_01':self.row(f'P{i}_01',str(i)) for i in range(17,24)}
        p=patch.object(b.acq,'expected_assets',side_effect=lambda root,ids:(self.meta,{v:{'expected_md5':'a'*32,'remote_key':f'videos/train/{v.split("_")[0]}/{v}.MP4','source_version':'55'} for v in ids}));p.start();self.addCleanup(p.stop)
    def row(self,vid,label,n=30,end=300):
        return {'video_id':vid,'participant_id':vid.split('_')[0],'annotation_count':n,'annotated_end_seconds':end,**{k:Counter({label:n}) for k in b.KINDS}}
    def select(self,n=5):return b.select(self.root,self.inv,self.cov,n,self.meta)
    def test_gain_cap(self):self.assertEqual(b.gain(self.row('P17_01','1'),self.cov),50)
    def test_saturated(self):self.assertEqual(b.gain(self.row('P17_01','0'),self.cov),0)
    def test_five_train_only(self):
        rows,_,_=self.select();self.assertEqual(len(rows),5);self.assertTrue(all(r['role']=='additional_train' for r in rows))
    def test_three(self):self.assertEqual(len(self.select(3)[0]),3)
    def test_invalid_count(self):
        with self.assertRaises(CohortError):self.select(6)
    def test_short(self):self.inv['P17_01']['annotated_end_seconds']=179;self.assertNotIn('P17_01',[r['video_id'] for r in self.select()[0]])
    def test_sparse(self):self.inv['P17_01']['annotation_count']=19;self.assertNotIn('P17_01',[r['video_id'] for r in self.select()[0]])
    def test_distinct_participants(self):
        self.inv['P17_02']=self.row('P17_02','2',100);r,_,_=self.select();self.assertEqual(len({v['participant_id'] for v in r}),5)
    def test_marginal_update(self):
        self.inv['P18_01']=self.row('P18_01','17');r,_,_=self.select();self.assertNotIn('P18_01',[v['video_id'] for v in r])
    def test_duration_preference(self):self.inv['P17_01']['annotated_end_seconds']=901;self.assertNotIn('P17_01',[r['video_id'] for r in self.select()[0]])
    def test_deterministic(self):self.assertEqual(self.select(),self.select())
    def test_projection(self):self.assertEqual(self.select()[1]['verb_counts']['represented'],6)
    def test_insufficient(self):
        self.inv={};
        with self.assertRaises(CohortError):self.select()
    def test_metadata_mismatch(self):
        with self.assertRaises(CohortError):b.select(self.root,self.inv,self.cov,5,{})
    def plan(self):return {'status':'CLASS_BATCH_FROZEN','count':5,'fingerprint':'fp','videos':self.select()[0]}
    def test_frozen_guard(self):
        p=self.plan()
        with patch.object(b,'make_plan',return_value=p):self.assertEqual(b.freeze(self.root,5),p)
        with patch.object(b,'make_plan',return_value=dict(p,extra=True)):
            with self.assertRaises(CohortError):b.freeze(self.root,5)
    def test_browser(self):
        with patch.object(b,'freeze',return_value=self.plan()):r=b.run(self.root,'browser')
        self.assertEqual(r['status'],'BROWSER_LINKS_EXPORTED');self.assertIn('P17_01.MP4',(self.root/b.LINKS).read_text())
    def test_import_then_audit(self):
        def receipt(v):return {'video_id':v['video_id'],'video':{'duration_seconds':301.}}
        with patch.object(b,'freeze',return_value=self.plan()),patch.object(b.shutil,'which',return_value='probe'),patch.object(b.browser,'import_one',side_effect=lambda root,v,p,f:receipt(v)),patch.object(b.acq,'media_receipt',side_effect=lambda path,v,p:receipt(v)):
            self.assertEqual(b.run(self.root,'import',folder=self.root)['status'],'ALL_CLASS_BATCH_MEDIA_VERIFIED');self.assertEqual(b.run(self.root,'audit')['status'],'ALL_CLASS_BATCH_MEDIA_VERIFIED')
    def test_parallel_failure(self):
        def receipt(root,v,probe):
            if v['video_id']=='P17_01':raise CohortError('network')
            return {'video_id':v['video_id'],'video':{'duration_seconds':301.}}
        with patch.object(b,'freeze',return_value=self.plan()),patch.object(b.shutil,'which',return_value='probe'),patch.object(b.acq,'acquire_one',side_effect=receipt):
            r=b.run(self.root,'acquire');self.assertEqual(len(r['verified']),4);self.assertEqual(r['status'],'CLASS_BATCH_INCOMPLETE')
    def test_lock(self):
        with b.acq.run_lock(self.root):
            with self.assertRaises(CohortError):b.run(self.root,'browser')
    def test_inventory_exclusion(self):
        rows=[{'video_id':'P05_01','participant_id':'P05'}, {'video_id':'P17_01','participant_id':'P17','start_timestamp':'00:00:00.0','stop_timestamp':'00:05:00.0','verb_class':'2','noun_class':'3'}]
        with patch.object(b.acq,'csv_rows',return_value=rows):r=b.inventory(self.root,{'videos':{'P05_01':'P05','P17_01':'P17'}},{'P05'})
        self.assertEqual(set(r),{'P17_01'});self.assertEqual(r['P17_01']['pair_counts'],{'2:3':1})
    def test_invalid_duration(self):
        with patch.object(b,'freeze',return_value=self.plan()),patch.object(b.shutil,'which',return_value='probe'),patch.object(b.acq,'media_receipt',return_value={'video':{'duration_seconds':179.}}):
            self.assertEqual(b.run(self.root,'audit')['status'],'CLASS_BATCH_INCOMPLETE')
if __name__=='__main__':unittest.main()
