import sys,unittest,tempfile,subprocess,shutil
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import hardware_v450 as hw,research_v450 as r,decode_v450 as dec,models_v450 as models,recognition_v450 as seq
from actionlens.training_cohort_v160 import read_json,file_digest
from test_v420_studio import prediction
from test_v400_intelligence import motion
from actionlens.interaction_timeline_v360 import dense_rows

class Research(unittest.TestCase):
    def test_pareto(self):
        data={'a':{'x':2,'y':2},'b':{'x':1,'y':3},'c':{'x':3,'y':4}};self.assertEqual(r.frontier(data,{'x':1,'y':-1}),['a','c'])
    def test_pareto_tie(self):self.assertEqual(r.frontier({'b':{'x':1},'a':{'x':1}},{'x':1}),['a','b'])
    def test_pareto_nonfinite(self):
        with self.assertRaises(ValueError):r.frontier({'a':{'x':float('nan')}},{'x':1})
    def test_nvenc_block(self):
        with patch.object(hw.subprocess,'run',return_value=subprocess.CompletedProcess([],1,'','Driver does not support the required nvenc API version. Required: 13.1 Found: 13.0\nThe minimum required Nvidia driver for nvenc is 610.00 or newer')):
            a=hw.preflight('ffmpeg');self.assertEqual(a['required_api'],'13.1');self.assertEqual(a['available_api'],'13.0');self.assertEqual(a['minimum_driver'],'610.00');self.assertEqual(a['status'],'NVENC_UNAVAILABLE_RETAIN_SOFTWARE')
    def test_nvenc_pass(self):
        with patch.object(hw.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'','')):self.assertEqual(hw.preflight('ffmpeg')['status'],'NVENC_PREFLIGHT_PASS')
    def test_skip_before_encoding(self):
        with tempfile.TemporaryDirectory() as d, patch.object(hw,'preflight',return_value={'returncode':1}),patch.object(hw.quality,'study',side_effect=AssertionError('must not encode')):
            p=Path(d)/'skip';out=hw.study(Path('missing'),p,[],20,.15,'ff','fp');self.assertEqual(out['status'],'V450_HARDWARE_STUDY_SKIPPED');hw.quality.prev.verify(p)
    def test_download_explicit(self):
        with tempfile.TemporaryDirectory() as d,patch.object(models.urllib.request,'urlopen',side_effect=AssertionError('must not download')):
            with self.assertRaises(ValueError):models.provision(Path(d)/'model')
    def test_sequence(self):
        records=[{'interval':list(x),'probabilities':prediction(j//4%5,3)} for j,x in enumerate(seq.dense.cache.grid(20.,1.))];rows=dense_rows(records,20.,motion(20));N={i:{'key':str(i)} for i in range(300)};out,c=seq.sequence(rows,records,N);self.assertEqual(len(out),len(rows));self.assertEqual((out,c),seq.sequence(rows,records,N));self.assertEqual([x['reference'] for x in rows],[x['reference'] for x in out]);self.assertEqual([(x['start'],x['end']) for x in rows],[(x['start'],x['end']) for x in out]);self.assertTrue(all(a['candidate']['confidence']>=.8*b['reference']['confidence']-1e-9 for a,b in zip(out,rows)))
    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_phase_probe(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=25','-t','12','-c:v','libx264',str(p)],check=True,timeout=60);h=file_digest(p);x=dec.probe(p,[(2.317,6.317),(3.317,5.317),(3.817,4.817)],{'width':160,'height':96},shutil.which('ffmpeg'));self.assertEqual(len(x['candidates']['phase_corrected']['rgb_exact']),3);self.assertEqual(len(x['candidates']['phase_corrected']['per_frame_max_difference'][0]),8);self.assertFalse(x['automatic_promotion']);self.assertEqual(h,file_digest(p));print('V450 test phase:',x['candidates']['phase_corrected']['rgb_exact'],flush=True)
    def test_human_paired(self):
        from actionlens import human_v450 as h
        a={'status':'HUMAN_PREVIEW_RATINGS_COLLECTED_NOT_INDEPENDENT','reviewer':'r1','plan_sha256':'a'*64,'ratings':{'reference':dict.fromkeys(h.DIMS,3),'task':dict.fromkeys(h.DIMS,4)}};r=h.aggregate([a]);self.assertEqual(r['policies']['task']['relevance']['paired_mean_delta_vs_reference'],1)
        with self.assertRaises(ValueError):h.aggregate([a,a])
    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_source_bound_frames(self):
        from actionlens.training_cohort_v160 import canonical_sha
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'source.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=25','-t','4','-c:v','libx264',str(p)],check=True,timeout=60);plan={'source_sha256':file_digest(p)};frames=[{'time':i} for i in range(4)];dest=root/'pack'
            with patch.object(models.studio,'audit_plan',return_value=({},plan,{},frames)):r=models.frame_pack(root,p,'demo',dest,3)
            self.assertEqual(r['frames'],3);self.assertEqual(r['plan_sha256'],canonical_sha(plan));models.studio.prev.verify(dest);m=read_json(dest/'frames.json');self.assertEqual(m['source_sha256'],file_digest(p));self.assertEqual([f['time'] for f in m['frames']],[0,2,3])
if __name__=='__main__':unittest.main()
