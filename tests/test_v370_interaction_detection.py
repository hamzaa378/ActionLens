import copy,unittest,sys,math,tempfile,subprocess,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import interaction_detection_v370 as m
from actionlens import interaction_timeline_v360 as old
from test_v360_interaction_timeline import dense

def frame(t,hand=True,label='cup',box=None):
    return {'time':t,'hands':[[[.5,.5] for _ in range(21)]] if hand else [],'objects':[{'label':label,'score':.9,'box':box or [.4,.4,.6,.6]}]}
def local():
    r=dense(12);e={k:old.events(r,k) for k in ('reference','candidate')};return {'duration':12.,'rows':r,'events':e,'summaries':{'reference_diverse_motion':old.select_summary(e['reference'],12.,'diverse_motion')}}
class DetectionTests(unittest.TestCase):
    def test_iou_identical(self):self.assertEqual(m.iou([0,0,1,1],[0,0,1,1]),1)
    def test_iou_disjoint(self):self.assertEqual(m.iou([0,0,.2,.2],[.3,.3,1,1]),0)
    def test_distance_inside(self):self.assertEqual(m.distance([.5,.5],[.4,.4,.6,.6]),0)
    def test_distance_outside(self):self.assertAlmostEqual(m.distance([.8,.5],[.4,.4,.6,.6]),.2)
    def test_persistence(self):
        r,e=m.evidence([frame(0),frame(1),frame(2)],3);self.assertEqual([x['persistent_objects'] for x in r],[0,1,1]);self.assertEqual(e[0]['samples'],3)
    def test_person_excluded(self):self.assertEqual(m.evidence([frame(0,label='person'),frame(1,label='person')],2)[1],[])
    def test_no_hands(self):self.assertEqual(m.evidence([frame(0,False),frame(1,False)],2)[1],[])
    def test_far(self):self.assertEqual(m.evidence([frame(0,box=[0,0,.1,.1]),frame(1,box=[0,0,.1,.1])],2)[1],[])
    def test_discontinuous(self):self.assertEqual(m.evidence([frame(0),frame(1,False),frame(2)],3)[1],[])
    def test_label_switch(self):self.assertEqual(m.evidence([frame(0),frame(1,label='bottle')],2)[1],[])
    def test_invalid_landmark(self):
        r=frame(0);r['hands'][0][0][0]=math.nan
        with self.assertRaises(ValueError):m.validate_frames([r],1)
    def test_invalid_box(self):
        with self.assertRaises(ValueError):m.validate_frames([frame(0,box=[.8,.8,.1,.1])],1)
    def test_missing_frames(self):
        with self.assertRaises(ValueError):m.validate_frames([frame(0)],5)
    def test_wrong_time(self):
        with self.assertRaises(ValueError):m.validate_frames([frame(1)],1)
    def test_no_mutation(self):
        l=local();saved=copy.deepcopy(l);m.integrate(l,[frame(i) for i in range(12)]);self.assertEqual(l,saved)
    def test_budget(self):
        _,_,plans,_,_,_=m.integrate(local(),[frame(i) for i in range(12)]);self.assertEqual(len(plans),3);self.assertTrue(all(p['selected_seconds']<=1.8+1e-7 for p in plans.values()))
    def test_reference_retained(self):
        l=local();rows,_,plans,_,_,_=m.integrate(l,[frame(i) for i in range(12)]);self.assertEqual([r['reference'] for r in rows],[r['reference'] for r in l['rows']]);self.assertEqual(plans['reference_diverse_motion'],l['summaries']['reference_diverse_motion'])
    def test_gating(self):
        l=local();l['rows'][4]['candidate']={**l['rows'][4]['candidate'],'noun_class':3}
        a=m.integrate(l,[frame(i,False) for i in range(12)]);b=m.integrate(l,[frame(i) for i in range(12)]);self.assertEqual(a[-1],0);self.assertEqual(b[-1],1)
    def test_replay(self):
        l=local();f=[frame(i) for i in range(12)];self.assertEqual(m.integrate(l,f),m.integrate(l,f))
    def test_end_to_end_replay_and_tamper(self):
        from unittest.mock import patch
        from contextlib import ExitStack
        from actionlens.epic_actions import Action
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();vid='P22_103';media=root/'source.mp4';media.write_bytes(b'synthetic media')
            for rel in (m.ANNOTATION_REL,m.CHECKPOINT_REL,m.ENV,Path('scripts/detector_worker_v370.py'),*(m.ASSETS/n for n in m.NAMES)):
                path=root/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'synthetic')
            entry={'video_id':vid,'duration':12.,'media_sha256':m.file_digest(media)}
            sp={'annotation_sha256':m.file_digest(root/m.ANNOTATION_REL),'checkpoint_sha256':m.file_digest(root/m.CHECKPOINT_REL)}
            def worker(args,**kwargs):
                import json
                Path(args[args.index('--output')+1]).write_text(json.dumps([frame(i) for i in range(12)]))
            with ExitStack() as stack:
                stack.enter_context(patch.object(m,'verified_baseline',return_value=({vid:entry},{vid:local()},{},sp)))
                stack.enter_context(patch.object(m,'require_video_tools',return_value=('ffmpeg','ffprobe')))
                stack.enter_context(patch.object(m.old.cache.acq,'paths',return_value=media))
                stack.enter_context(patch.object(m.subprocess,'check_output',return_value='mediapipe==0.10.21'))
                stack.enter_context(patch.object(m.subprocess,'run',side_effect=worker))
                stack.enter_context(patch.object(m,'read_actions',return_value=[Action(vid,'a',0,12,'take','cup',1,2)]))
                a=m.run(root,'run');b=m.run(root,'audit');self.assertEqual(a,b)
                self.assertEqual(a['aggregate']['frames'],12);self.assertEqual(a['aggregate']['episodes'],1)
                (root/m.R/'experiment/review.html').write_text('tampered')
                with self.assertRaises(ValueError):m.run(root,'audit')
                self.assertEqual(media.read_bytes(),b'synthetic media')
    def test_audio_smoke(self):
        ffmpeg,ffprobe=shutil.which('ffmpeg'),shutil.which('ffprobe')
        if not ffmpeg or not ffprobe:self.skipTest('FFmpeg unavailable')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);src=p/'source.mp4';out=p/'summary.mp4'
            subprocess.run([ffmpeg,'-v','error','-f','lavfi','-i','testsrc2=size=160x90:rate=25:duration=12','-f','lavfi','-i','sine=frequency=440:duration=12','-c:v','libx264','-c:a','aac','-shortest',str(src)],check=True,timeout=30)
            h=m.file_digest(src);m.encode_highlights(src,out,[{'start':1,'end':1.8},{'start':8,'end':9}],ffmpeg,audio=True);meta=m.probe_video(out,ffprobe)
            self.assertTrue(meta['has_audio']);self.assertLessEqual(abs(meta['duration_seconds']-1.8),.15);self.assertEqual(m.file_digest(src),h)
if __name__=='__main__':unittest.main()
