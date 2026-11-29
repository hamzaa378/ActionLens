import csv, hashlib, tempfile, unittest, sys
from pathlib import Path
from unittest.mock import patch, Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from actionlens import batch_acquisition_v250 as b
from actionlens.training_cohort_v160 import CohortError, write_report

class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve();self.payload=b'fixture video';self.md5=hashlib.md5(self.payload).hexdigest()
        self.vids=[p+'_01' for p in b.ORDER];self.row={'video_id':'P07_01','participant_id':'P07','role':'additional_train','expected_md5':self.md5}
        data=self.root/b.REPO/'data';data.mkdir(parents=True)
        self.csv(data/b.META[0],['video_id','split'],[[v,'train'] for v in self.vids])
        self.csv(data/b.META[1],['video_id','ar_train'],[[v,'True'] for v in self.vids])
        self.csv(data/b.META[2],['version','file_remote_path','md5'],[['55',f'videos/train/{v[:3]}/{v}.MP4',self.md5] for v in self.vids])
        write_report(self.root/b.PROPOSAL,{'annotation_sha256':'a','expansion_proposal':[{'participant_id':v[:3],'video_id':v,'proposed_role':'new_development' if v[:3] in ('P11','P12') else 'additional_train'} for v in self.vids]})
        self.catalog=patch.object(b,'training_catalog',return_value={'training_metadata_sha256':'a','videos':{v:v[:3] for v in self.vids}});self.catalog.start();self.addCleanup(self.catalog.stop)
        self.lock=patch.object(b,'load_lock',return_value={'cohort_fingerprint':'old','train':[{'participant_id':'P02','video_id':'P02_01'}],'development':[{'participant_id':'P05','video_id':'P05_01'}]});self.lock.start();self.addCleanup(self.lock.stop)
        self.repo=patch.object(b,'repo_identity',return_value={'origin':b.ORIGIN,'commit':'fixture','script_sha256':'b'});self.repo.start();self.addCleanup(self.repo.stop)
        self.probe=patch.object(b,'probe_video',return_value={'probe_status':'PROBED_UNVERIFIED','width':1920,'height':1080,'duration_seconds':12});self.probe.start();self.addCleanup(self.probe.stop)
    def csv(self,path,header,rows):
        with path.open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
    def media(self,row=None,staged=False,payload=None):
        p=b.paths(self.root,row or self.row,staged);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(self.payload if payload is None else payload);return p
    def test_01_five(self):
        plan=b.make_plan(self.root);self.assertEqual(len(plan['videos']),5);self.assertEqual([r['role'] for r in plan['videos']].count('new_development'),2)
    def test_02_three(self):self.assertEqual(len(b.make_plan(self.root,3)['videos']),3)
    def test_03_four(self):self.assertEqual(len(b.make_plan(self.root,4)['videos']),4)
    def test_04_bounds(self):
        for n in (0,2,6,99):
            with self.assertRaises(CohortError):b.make_plan(self.root,n)
    def test_05_no_p10(self):self.assertNotIn('P10_01',[r['video_id'] for r in b.make_plan(self.root)['videos']])
    def test_06_frozen_repeat(self):self.assertEqual(b.freeze(self.root,5),b.freeze(self.root,5))
    def test_07_frozen_count(self):
        b.freeze(self.root,5)
        with self.assertRaises(CohortError):b.freeze(self.root,3)
    def test_08_metadata_tamper(self):
        b.freeze(self.root,5);p=self.root/b.REPO/'data'/b.META[2];p.write_text(p.read_text()+'\n')
        with self.assertRaises(CohortError):b.checked_plan(self.root)
    def test_09_missing_md5(self):
        p=self.root/b.REPO/'data'/b.META[2];self.csv(p,['version','file_remote_path','md5'],[])
        with self.assertRaises(CohortError):b.make_plan(self.root)
    def test_10_errata_md5(self):
        data=self.root/b.REPO/'data';key='videos/train/P07/P07_01.MP4'
        self.csv(data/'errata.csv',['rdsf_path','dropbox_path'],[[key,'https://example.org/file']])
        with (data/b.META[2]).open('a') as f:f.write(f'errata,{key},{self.md5}\n')
        self.assertEqual(b.expected_assets(self.root,['P07_01'])[1]['P07_01']['source_version'],'errata')
    def test_11_existing_prediction(self):
        p=self.root/b.OUT_REL/'P07_01_tsm_windows.json';p.parent.mkdir(parents=True);p.write_text('{}')
        with self.assertRaises(CohortError):b.freeze(self.root,5)
    def test_12_existing_valid(self):
        p=self.media();self.assertEqual(b.acquire_one(self.root,self.row,'fake')['md5'],self.md5);self.assertEqual(p.read_bytes(),self.payload)
    def test_13_existing_bad_protected(self):
        p=self.media(payload=b'bad')
        with patch.object(b,'download_one') as d:
            with self.assertRaises(CohortError):b.acquire_one(self.root,self.row,'fake')
            d.assert_not_called()
        self.assertEqual(p.read_bytes(),b'bad')
    def test_14_stage_promote(self):
        p=self.media(staged=True);b.acquire_one(self.root,self.row,'fake');self.assertFalse(p.exists());self.assertEqual(b.paths(self.root,self.row).read_bytes(),self.payload)
    def test_15_no_overwrite(self):
        p=self.media();s=self.media(staged=True)
        with self.assertRaises(CohortError):b.promote(s,p)
        self.assertTrue(s.exists())
    def test_16_probe_failure(self):
        p=self.media()
        with patch.object(b,'probe_video',return_value={'probe_status':'PROBE_FAILED'}):
            with self.assertRaises(CohortError):b.media_receipt(p,self.row,'fake')
    def test_17_command_bounded(self):
        cmd=b.command(self.root,self.row);self.assertEqual(cmd[cmd.index('--specific-videos')+1],'P07_01');self.assertNotIn('--participants',cmd);self.assertIn('--verify-ssl',cmd)
    def test_18_space_block(self):
        with patch.object(b,'free_bytes',return_value=0),patch.object(b.subprocess,'Popen') as p:
            with self.assertRaises(CohortError):b.download_one(self.root,self.row)
            p.assert_not_called()
    def test_19_running_space_guard(self):
        p=Mock();p.poll.return_value=None
        with patch.object(b,'free_bytes',side_effect=[b.START_FREE,0]),patch.object(b.subprocess,'Popen',return_value=p):
            with self.assertRaises(CohortError):b.download_one(self.root,self.row)
        p.terminate.assert_called_once()
    def test_20_lock(self):
        with b.run_lock(self.root):
            with self.assertRaises(CohortError):
                with b.run_lock(self.root):pass
        self.assertFalse((self.root/'_state/v250_acquisition.lock').exists())
    def test_21_batch_success(self):
        def dl(root,row):self.media(row,staged=True)
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b,'download_one',side_effect=dl) as d:
            r=b.run(self.root);self.assertEqual(r['status'],'ALL_BATCH_MEDIA_VERIFIED');self.assertEqual(d.call_count,5)
            r=b.run(self.root);self.assertEqual(d.call_count,5);self.assertEqual(len(r['verified']),5)
            self.assertEqual(b.run(self.root,download=False)['status'],'ALL_BATCH_MEDIA_VERIFIED')
    def test_22_partial_failure_continue(self):
        def dl(root,row):
            if row['video_id']=='P08_01':raise CohortError('network')
            self.media(row,staged=True)
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b,'download_one',side_effect=dl):
            r=b.run(self.root);self.assertEqual(r['status'],'BATCH_INCOMPLETE');self.assertEqual(len(r['verified']),4);self.assertEqual(r['failures'][0]['video_id'],'P08_01')
    def test_23_audit_no_download(self):
        b.freeze(self.root,5)
        with patch.object(b.shutil,'which',return_value='ffprobe'),patch.object(b,'download_one') as d:
            self.assertEqual(b.run(self.root,download=False)['status'],'BATCH_INCOMPLETE');d.assert_not_called()
    def test_24_link_guard(self):
        p=self.media();q=self.root/'other';q.write_bytes(self.payload)
        with patch.object(Path,'resolve',return_value=q):
            with self.assertRaises(CohortError):b.paths(self.root,self.row)
    def test_25_role_lock(self):
        plan=b.freeze(self.root,5);plan['videos'][0]['role']='new_development';write_report(self.root/b.PLAN,plan)
        with self.assertRaises(CohortError):b.checked_plan(self.root)
    def test_26_same_batch_only(self):
        b.freeze(self.root,5)
        self.assertEqual(b.checked_plan(self.root)['count'],5)
