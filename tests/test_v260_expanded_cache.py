import sys,tempfile,unittest,copy
from pathlib import Path
from unittest.mock import patch,Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import expanded_cache_v260 as c
from actionlens.training_cohort_v160 import CohortError,write_report,file_digest

class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        self.e={'video_id':'P07_01','participant_id':'P07','role':'additional_train','duration':3.2,'width':16,'height':16}
        media=c.acq.paths(self.root,self.e);media.parent.mkdir(parents=True);media.write_bytes(b'media');self.e['media_sha256']=file_digest(media)
        cp=self.root/c.CHECKPOINT_REL;cp.parent.mkdir(parents=True);cp.write_bytes(b'checkpoint')
        self.plan={'videos':[self.e],'checkpoint_sha256':file_digest(cp)}
        self.p=[1/97]*97+[1/300]*300
    def predict(self,a,b):return self.p[:]
    def records(self):return [{'interval':list(x),'probabilities':[self.p[:],self.p[:],self.p[:]]} for x in c.grid(self.e['duration'],1.)]
    def result(self):return c.envelope(self.plan,self.e,self.records(),1.)
    def test_collect(self):
        r=c.collect(self.root,self.plan,self.e,self.predict);self.assertEqual(len(r['records']),3);self.assertTrue(c.target(self.root,self.e).exists())
    def test_skip(self):
        c.collect(self.root,self.plan,self.e,self.predict);p=Mock(side_effect=AssertionError);c.collect(self.root,self.plan,self.e,p);p.assert_not_called()
    def test_resume(self):
        rec=self.records()[:2];write_report(c.target(self.root,self.e).with_suffix('.partial.json'),c.envelope(self.plan,self.e,rec,2.));p=Mock(side_effect=self.predict);r=c.collect(self.root,self.plan,self.e,p);self.assertEqual(r['records'],self.records());self.assertEqual(p.call_count,2)
    def test_bad_identity(self):
        r=self.result();r['identity']['video_id']='P08_01';self.assertRaises(CohortError,c.validate,r,self.plan,self.e)
    def test_bad_hash(self):
        r=self.result();r['records_sha256']='x';self.assertRaises(CohortError,c.validate,r,self.plan,self.e)
    def test_bad_interval(self):
        r=self.records();r[0]['interval']=[0,1];self.assertRaises(CohortError,c.validate,c.envelope(self.plan,self.e,r,0),self.plan,self.e)
    def test_incomplete(self):self.assertRaises(CohortError,c.validate,c.envelope(self.plan,self.e,self.records()[:-1],0),self.plan,self.e)
    def test_partial(self):self.assertEqual(len(c.validate(c.envelope(self.plan,self.e,self.records()[:1],0),self.plan,self.e,True)),1)
    def test_bad_probability(self):
        r=self.records();r[0]['probabilities'][0][0]=-1;self.assertRaises(ValueError,c.validate,c.envelope(self.plan,self.e,r,0),self.plan,self.e)
    def test_missing(self):self.assertEqual(c.audit(self.root,self.plan)['missing'],['P07_01'])
    def test_invalid(self):
        write_report(c.target(self.root,self.e),{'identity':{}});self.assertEqual(len(c.audit(self.root,self.plan)['invalid']),1)
    def test_audit_complete(self):
        c.collect(self.root,self.plan,self.e,self.predict);self.assertEqual(c.audit(self.root,self.plan)['status'],'ALL_EXPANSION_CACHES_VERIFIED')
    def test_media_changed(self):
        c.acq.paths(self.root,self.e).write_bytes(b'changed');self.assertRaises(CohortError,c.collect,self.root,self.plan,self.e,self.predict);self.assertFalse(c.target(self.root,self.e).exists())
    def test_checkpoint_changed(self):
        (self.root/c.CHECKPOINT_REL).write_bytes(b'changed');self.assertRaises(CohortError,c.collect,self.root,self.plan,self.e,self.predict)
    def test_frozen_plan(self):
        with patch.object(c,'make_plan',return_value=self.plan):self.assertEqual(c.freeze(self.root),self.plan)
        with patch.object(c,'make_plan',return_value={'different':True}):self.assertRaises(CohortError,c.freeze,self.root)
    def test_batch_reject_incomplete(self):
        write_report(self.root/c.acq.REPORT,{'status':'BATCH_INCOMPLETE'})
        with patch.object(c.acq,'checked_plan',return_value={'count':5,'fingerprint':'a'}):self.assertRaises(CohortError,c.make_plan,self.root)
    def test_no_labels(self):
        r=c.audit(self.root,self.plan);self.assertFalse(r['labels_scored']);self.assertFalse(r['automatic_promotion'])
    def test_batch_resume_skips(self):
        c.collect(self.root,self.plan,self.e,self.predict)
        with patch.object(c,'freeze',return_value=self.plan),patch.object(c,'native_predictor',side_effect=AssertionError):self.assertEqual(c.run(self.root,'run')['status'],'ALL_EXPANSION_CACHES_VERIFIED')
if __name__=='__main__':unittest.main()
