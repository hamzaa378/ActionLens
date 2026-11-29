import csv, tempfile, unittest, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import second_batch_v280 as b
from actionlens.training_cohort_v160 import CohortError, write_report, canonical_sha, read_json

class SecondBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.inventory={f'P{i:02}_01':{'participant_id':f'P{i:02}','video_id':f'P{i:02}_01','annotation_count':40,'annotated_end_seconds':300.} for i in range(13,20)}
        self.meta={'md5.csv':'hash'}
        self.asset=patch.object(b.acq,'expected_assets',side_effect=lambda root,vids:(self.meta,{v:{'expected_md5':'a'*32,'remote_key':v,'source_version':'55'} for v in vids}));self.asset.start();self.addCleanup(self.asset.stop)
        self.catalog={'videos':{v:s['participant_id'] for v,s in self.inventory.items()},'training_metadata_sha256':'ann'}
        for obj,name,value in [(b,'training_catalog',self.catalog),(b,'load_lock',{'cohort_fingerprint':'original','train':[{'participant_id':'P02'}],'development':[{'participant_id':'P05'}]}),(b.acq,'checked_plan',{'fingerprint':'first','videos':[{'participant_id':'P07'},{'participant_id':'P11'}],'metadata_sha256':self.meta}),(b.acq,'repo_identity',{'origin':b.acq.ORIGIN})]:
            p=patch.object(obj,name,return_value=value);p.start();self.addCleanup(p.stop)
        p={'annotation_sha256':'ann','roles':b.ev.ROLES};write_report(self.root/b.ev.PLAN,p)
        write_report(self.root/b.ev.RESULT,{'status':'EXPANDED_FIXED_POLICIES_NO_PROMOTION','plan_sha256':canonical_sha(p),'per_video':dict.fromkeys(b.ev.ROLES,{}),'selection_performed':False,'automatic_promotion':False})
        self.inv=patch.object(b,'annotation_inventory',return_value=self.inventory);self.inv.start();self.addCleanup(self.inv.stop)
    def test_select_five(self):
        _,r=b.select(self.root,self.inventory,5);self.assertEqual(len(r),5);self.assertEqual(len({s['participant_id'] for s in r}),5);self.assertEqual([s['role'] for s in r].count('new_development'),2)
    def test_select_four(self):self.assertEqual([s['role'] for s in b.select(self.root,self.inventory,4)[1]].count('new_development'),2)
    def test_select_three(self):self.assertEqual([s['role'] for s in b.select(self.root,self.inventory,3)[1]].count('new_development'),1)
    def test_bad_count(self):
        with self.assertRaises(CohortError):b.select(self.root,self.inventory,6)
    def test_short_excluded(self):
        self.inventory['P13_01']['annotated_end_seconds']=179.;self.assertNotIn('P13_01',[s['video_id'] for s in b.select(self.root,self.inventory,5)[1]])
    def test_sparse_excluded(self):
        self.inventory['P13_01']['annotation_count']=19;self.assertNotIn('P13_01',[s['video_id'] for s in b.select(self.root,self.inventory,5)[1]])
    def test_preferred_coverage(self):
        self.inventory['P13_02']=dict(self.inventory['P13_01'],video_id='P13_02',annotation_count=80);self.assertEqual(b.select(self.root,self.inventory,5)[1][0]['video_id'],'P13_02')
    def test_preferred_duration(self):
        self.inventory['P13_02']=dict(self.inventory['P13_01'],video_id='P13_02',annotation_count=800,annotated_end_seconds=901);self.assertEqual(b.select(self.root,self.inventory,5)[1][0]['video_id'],'P13_01')
    def test_unavailable_skipped(self):
        def assets(root,vids):
            if vids==['P13_01']:raise CohortError('No official MD5 for P13_01')
            return self.meta,{v:{'expected_md5':'a'*32} for v in vids}
        with patch.object(b.acq,'expected_assets',side_effect=assets):self.assertEqual(b.select(self.root,self.inventory,5)[1][0]['video_id'],'P14_01')
    def test_conflicting_assets_block(self):
        with patch.object(b.acq,'expected_assets',side_effect=CohortError('Conflicting official MD5')):
            with self.assertRaises(CohortError):b.select(self.root,self.inventory,5)
    def test_insufficient(self):
        with self.assertRaises(CohortError):b.select(self.root,{},5)
    def test_excluded_passed(self):
        p=b.make_plan(self.root,5);self.assertEqual(p['excluded_participants'],['P01','P02','P05','P07','P11'])
    def test_freeze_repeat(self):self.assertEqual(b.freeze(self.root,5),b.freeze(self.root,5))
    def test_count_change_rejected(self):
        b.freeze(self.root,5)
        with self.assertRaises(CohortError):b.freeze(self.root,3)
    def test_evaluation_change(self):
        b.freeze(self.root,5);p=read_json(self.root/b.ev.RESULT);p['extra']=True;write_report(self.root/b.ev.RESULT,p)
        with self.assertRaises(CohortError):b.freeze(self.root,5)
    def test_missing_eval(self):
        (self.root/b.ev.RESULT).unlink()
        with self.assertRaises(FileNotFoundError):b.freeze(self.root,5)
    def test_old_prediction(self):
        p=self.root/b.OUT_REL/'P13_01_tsm_windows.json';p.parent.mkdir(parents=True);p.write_text('{}')
        with self.assertRaises(CohortError):b.freeze(self.root,5)
    def test_all_acquire_and_audit(self):
        def receipt(root,row,ffprobe):return {'video_id':row['video_id'],'video':{'duration_seconds':301.}}
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b.acq,'acquire_one',side_effect=receipt) as dl,patch.object(b.acq,'media_receipt',side_effect=lambda path,row,probe:receipt(None,row,probe)):
            self.assertEqual(b.run(self.root)['status'],'ALL_SECOND_BATCH_MEDIA_VERIFIED');self.assertEqual(dl.call_count,5)
            self.assertEqual(b.run(self.root,mode='audit')['status'],'ALL_SECOND_BATCH_MEDIA_VERIFIED');self.assertEqual(dl.call_count,5)
    def test_continue_failure(self):
        def receipt(root,row,ffprobe):
            if row['video_id']=='P13_01':raise CohortError('network failure')
            return {'video':{'duration_seconds':301.}}
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b.acq,'acquire_one',side_effect=receipt):
            r=b.run(self.root);self.assertEqual(r['status'],'SECOND_BATCH_INCOMPLETE');self.assertEqual(len(r['verified']),4)
    def test_duration_guard(self):
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b.acq,'acquire_one',return_value={'video':{'duration_seconds':299.}}):
            self.assertEqual(len(b.run(self.root)['failures']),5)
    def test_metadata_only(self):
        self.inv.stop();path=self.root/b.ANNOTATION_REL;path.parent.mkdir(parents=True)
        with path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['video_id','participant_id','start_timestamp','stop_timestamp','verb_class']);w.writerows([['P13_01','P13','00:00:01','00:03:01','unread'],['P13_01','P13','00:03:02','00:03:03','unread'],['P14_01','P14','00:00:01','00:03:01','unread']])
        r=b.annotation_inventory(self.root,self.catalog,{'P14'});self.assertEqual(r['P13_01']['annotation_count'],2);self.assertEqual(r['P13_01']['annotated_end_seconds'],183);self.assertNotIn('P14_01',r)
    def test_parallel_acquire(self):
        import threading
        barrier=threading.Barrier(3)
        def receipt(root,row,ffprobe):
            if row['video_id'] in ('P13_01','P14_01','P15_01'):barrier.wait(timeout=3)
            return {'video_id':row['video_id'],'video':{'duration_seconds':301.}}
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b.acq,'acquire_one',side_effect=receipt):
            r=b.run(self.root,workers=3)
        self.assertEqual(r['status'],'ALL_SECOND_BATCH_MEDIA_VERIFIED')
        self.assertEqual([r['video_id'] for r in r['verified']],[f'P{i}_01' for i in range(13,18)])
    def test_parallel_failure(self):
        def receipt(root,row,ffprobe):
            if row['video_id']=='P14_01':raise CohortError('network failure')
            return {'video_id':row['video_id'],'video':{'duration_seconds':301.}}
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b.acq,'acquire_one',side_effect=receipt):
            r=b.run(self.root,workers=3)
        self.assertEqual(r['status'],'SECOND_BATCH_INCOMPLETE');self.assertEqual(len(r['verified']),4)
    def test_workers_guard(self):
        with self.assertRaises(CohortError):b.run(self.root,workers=4)
    def test_browser_plan(self):
        r=b.run(self.root,mode='browser');self.assertEqual(r['status'],'BROWSER_LINKS_EXPORTED');self.assertTrue(Path(r['path']).is_file())
    def test_import_mode(self):
        def receipt(root,row,ffprobe,folder):return {'video_id':row['video_id'],'video':{'duration_seconds':301.}}
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b.browser,'import_one',side_effect=receipt) as importer,patch.object(b.acq,'acquire_one') as network:
            self.assertEqual(b.run(self.root,mode='import',browser_folder=self.root)['status'],'ALL_SECOND_BATCH_MEDIA_VERIFIED');self.assertEqual(importer.call_count,5);network.assert_not_called()
