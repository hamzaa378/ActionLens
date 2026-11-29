import hashlib, tempfile, unittest, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import browser_acquisition_v281 as b
from actionlens.training_cohort_v160 import CohortError

class BrowserTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name).resolve();self.folder=self.root/'browser';self.folder.mkdir();self.data=b'valid fake media';self.row={'video_id':'P13_01','participant_id':'P13','role':'additional_train','remote_key':'videos/train/P13/P13_01.MP4','source_version':'55','expected_md5':hashlib.md5(self.data).hexdigest()};self.src=self.folder/'P13_01.MP4';self.src.write_bytes(self.data)
        (self.root/b.acq.MEDIA).mkdir(parents=True);self.final=b.acq.paths(self.root,self.row);self.staged=b.acq.paths(self.root,self.row,True)
        for name,value in [('free_bytes',20*b.acq.GIB),('probe_video',{'duration_seconds':301.,'width':1920,'height':1080,'probe_status':'PROBED_UNVERIFIED'})]:
            p=patch.object(b.acq,name,return_value=value);p.start();self.addCleanup(p.stop)
    def test_epic55_link(self):self.assertEqual(b.direct_url(self.root,self.row),b.BASES['55']+'/'+self.row['remote_key'])
    def test_epic100_link(self):
        row=dict(self.row,video_id='P13_101',remote_key='P13/videos/P13_101.MP4',source_version='100');self.assertEqual(b.direct_url(self.root,row),b.BASES['100']+'/'+row['remote_key'])
    def test_bad_path(self):
        with self.assertRaises(CohortError):b.direct_url(self.root,dict(self.row,remote_key='../video'))
    def test_bad_version(self):
        with self.assertRaises(CohortError):b.direct_url(self.root,dict(self.row,source_version='100'))
    def test_errata_link(self):
        with patch.object(b.acq,'csv_rows',return_value=[{'rdsf_path':self.row['remote_key'],'dropbox_path':'https://www.dropbox.com/s/file?dl=1'}]):self.assertEqual(b.direct_url(self.root,dict(self.row,source_version='errata')),'https://www.dropbox.com/s/file?dl=1')
    def test_errata_host_guard(self):
        with patch.object(b.acq,'csv_rows',return_value=[{'rdsf_path':self.row['remote_key'],'dropbox_path':'https://example.org/file'}]):
            with self.assertRaises(CohortError):b.direct_url(self.root,dict(self.row,source_version='errata'))
    def test_export(self):
        r=b.export_links(self.root,{'videos':[self.row],'count':1,'fingerprint':'x'});s=Path(r['path']).read_text();self.assertIn(b.direct_url(self.root,self.row),s);self.assertIn(self.row['expected_md5'],s)
    def test_import_keeps_source_and_partial(self):
        self.staged.parent.mkdir(parents=True);partial=Path(str(self.staged)+'.part');partial.write_bytes(b'partial')
        r=b.import_one(self.root,self.row,'ffprobe',self.folder);self.assertEqual(r['md5'],self.row['expected_md5']);self.assertEqual(self.final.read_bytes(),self.data);self.assertEqual(self.src.read_bytes(),self.data);self.assertEqual(partial.read_bytes(),b'partial')
    def test_invalid_md5(self):
        self.src.write_bytes(b'bad')
        with self.assertRaises(CohortError):b.import_one(self.root,self.row,'ffprobe',self.folder)
        self.assertFalse(self.final.exists())
    def test_low_disk(self):
        with patch.object(b.acq,'free_bytes',return_value=b.acq.RESERVE):
            with self.assertRaises(CohortError):b.import_one(self.root,self.row,'ffprobe',self.folder)
        self.assertFalse(self.final.exists())
    def test_protect_existing(self):
        self.final.parent.mkdir(parents=True);self.final.write_bytes(b'wrong')
        with self.assertRaises(CohortError):b.import_one(self.root,self.row,'ffprobe',self.folder)
        self.assertEqual(self.final.read_bytes(),b'wrong')
    def test_skip_valid_final(self):
        self.final.parent.mkdir(parents=True);self.final.write_bytes(self.data);self.src.unlink();self.assertEqual(b.import_one(self.root,self.row,'ffprobe',self.folder)['md5'],self.row['expected_md5'])
    def test_missing_browser_file(self):
        self.src.unlink()
        with self.assertRaises(CohortError):b.import_one(self.root,self.row,'ffprobe',self.folder)
