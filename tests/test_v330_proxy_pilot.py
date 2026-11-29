import tempfile,unittest,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import proxy_pilot_v330 as s
from actionlens.training_cohort_v160 import CohortError,write_report,file_digest

class ProxyPilotTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.root=Path(self.t.name).resolve()
        self.e={'video_id':'P22_103','participant_id':'P22','role':'additional_train','width':1920,'height':1080,'duration':10.}
        self.p=[1/97]*97+[1/300]*300
    def test_uniform_fixed_sample(self):
        grid=s.cache.grid(793.856,1.);i=s.sample_indices(grid)
        self.assertEqual(len(i),48);self.assertEqual(len(set(i)),48);self.assertEqual(i[0],0);self.assertTrue(all(grid[j][1]-grid[j][0]>=4 for j in i))
    def test_small_sample(self):self.assertEqual(s.sample_indices([(0,4),(1,5),(2,3)],48),[0,1])
    def test_no_full_anchor(self):
        with self.assertRaises(CohortError):s.sample_indices([(0,3)])
    def test_invalid_profile(self):
        with self.assertRaises(CohortError):s.proxy_path(self.root,'P22_103','unknown')
    def test_no_dev_media(self):
        with self.assertRaises(CohortError):s.proxy_path(self.root,'P05_01','720p30')
    def test_proxy_isolated(self):self.assertIn('proxies',s.proxy_path(self.root,'P22_103','720p30').parts)
    def test_encode_no_overwrite(self):
        c=s.transcode_command('ffmpeg',Path('original.mp4'),Path('proxy.mp4'),s.PROFILES['720p30'],123)
        self.assertIn('-n',c);self.assertNotIn('-y',c);self.assertEqual(c[c.index('-fs')+1],'123');self.assertIn('-an',c)
    def test_replay_equal(self):self.assertEqual(s.replay_delta([self.p]*3,[self.p]*3),{'max_abs':0.,'top1_changes':0,'top5_set_changes':0})
    def test_replay_changed(self):
        q=self.p[:];q[3]+=.005;q[0]-=.005
        self.assertGreater(s.replay_delta([self.p]*3,[q]*3)['top1_changes'],0)
    def test_replay_invalid(self):
        with self.assertRaises(ValueError):s.replay_delta([self.p]*3,[[0.]*397]*3)
    def test_metadata(self):
        m={'probe_status':'PROBED_UNVERIFIED','height':720,'width':1280,'avg_fps':30.,'video_codec':'h264','has_audio':False,'video_stream_count':1,'duration_seconds':10.}
        with patch.object(s,'probe_video',return_value=m):self.assertEqual(s.proxy_metadata(Path('a'),self.e,s.PROFILES['720p30'],'probe'),m)
        for key,val in [('duration_seconds',9.),('has_audio',True),('width',640),('avg_fps',50.)]:
            with patch.object(s,'probe_video',return_value=dict(m,**{key:val})),self.assertRaises(CohortError):s.proxy_metadata(Path('a'),self.e,s.PROFILES['720p30'],'probe')
    def test_unpaired_receipt_blocks(self):
        path=s.proxy_path(self.root,'P22_103','720p30');path.parent.mkdir(parents=True);path.write_bytes(b'proxy')
        with self.assertRaises(CohortError):s.ensure_proxy(self.root,{}, {'entry':dict(self.e,media_sha256='x'),'original_bytes':100},'720p30','ffmpeg','ffprobe')
    def test_disk_guard(self):
        with patch.object(s.shutil,'disk_usage',return_value=type('Disk',(),{'free':1})()),self.assertRaises(CohortError):s.ensure_proxy(self.root,{}, {'entry':dict(self.e,media_sha256='x'),'original_bytes':100},'720p30','ffmpeg','ffprobe')
    def test_infer_and_reuse(self):
        media=self.root/'original.mp4';media.write_bytes(b'fixture');ck=self.root/s.CHECKPOINT_REL;ck.parent.mkdir(parents=True);ck.write_bytes(b'ck')
        plan={'checkpoint_sha256':file_digest(ck)};row={'entry':self.e,'sample_indices':[0,1]}
        a=s.infer(self.root,plan,row,'original',media,self.e,lambda *args:self.p[:]);self.assertEqual(len(a['records']),2)
        b=s.infer(self.root,plan,row,'original',media,self.e,lambda *args:self.fail('must reuse'));self.assertEqual(a,b)
        media.write_bytes(b'changed')
        with self.assertRaises(CohortError):s.infer(self.root,plan,row,'original',media,self.e,lambda *args:self.p[:])
    def test_invalid_mode(self):
        with self.assertRaises(CohortError):s.run(self.root,'delete')
