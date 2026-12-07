import sys,unittest,tempfile,contextlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import benchmark_v450 as b
from actionlens.training_cohort_v160 import write_report,canonical_sha,file_digest
from actionlens.epic_actions import Action
from test_v420_studio import prediction
from test_v400_intelligence import motion,frames

class Benchmark(unittest.TestCase):
    def test_frozen_five_video_replay_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);d=20.;entries={};local={};chs={};dhs={};p3={'synthetic':True};dp={'detector':'synthetic'};dh=canonical_sha(dp);baseline={'report.json':'mock'}
            def put(rel,data):
                q=root/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(data);return q
            ann=put(b.ANNOTATION_REL,b'fixture labels');ck=put(b.dense.CHECKPOINT_REL,b'fixture weights');vf=ann.parent;vfile=put(vf.relative_to(root)/'EPIC_100_verb_classes.csv',b'verbs');nfile=put(vf.relative_to(root)/'EPIC_100_noun_classes.csv',b'nouns')
            for rel,val in ((b.dense.third.PLAN,p3),(b.det.R/'plan.json',dp)):
                q=root/rel;q.parent.mkdir(parents=True,exist_ok=True);write_report(q,val)
            for i in range(5):
                vid=f'P{21+i}_01';media=put(Path('media')/(vid+'.mp4'),vid.encode());e={'video_id':vid,'duration':d,'media_sha256':file_digest(media)};entries[vid]=e;rec=[{'interval':list(x),'probabilities':prediction(j//4%5,3)} for j,x in enumerate(b.dense.cache.grid(d,1.))];cp=b.dense.cache.target(root,e,b.dense.third.DIR);write_report(cp,b.dense.cache.envelope(p3,e,rec,0.));chs[vid]=file_digest(cp);f=frames(20);dc=root/b.det.R/('detections_'+vid+'.json');write_report(dc,{'identity':{'plan_sha256':dh,'media_sha256':e['media_sha256']},'frames_sha256':canonical_sha(f),'frames':f});dhs[vid]=file_digest(dc);local[vid]={'rows':b.dense.dense_rows(rec,d,motion(20)),'summaries':{'reference_diverse_motion':{'segments':[{'start':0.,'end':3.}]}}}
            sp={'v320_plan_sha256':canonical_sha(p3),'videos':[{'entry':e,'cache_sha256':chs[k]} for k,e in entries.items()],'annotation_sha256':file_digest(ann),'checkpoint_sha256':file_digest(ck)};p={'baseline':baseline,'annotation_sha256':sp['annotation_sha256'],'cache_hashes':dhs,'vocab_sha256':file_digest(nfile)};w=root/'reports/v400/experiment';w.mkdir(parents=True);write_report(w/'plan.json',p);b.prev.manifest(w)
            N={i:{'key':'cup' if i==3 else str(i)} for i in range(300)};V={i:{'key':'wash' if i==0 else str(i)} for i in range(97)}
            with contextlib.ExitStack() as s:
                for obj,name,value in [(b,'V400_PLAN',canonical_sha(p)),(b.summary,'V370_PLAN',dh)]:s.enter_context(patch.object(obj,name,value))
                for obj,name,val in [(b.det,'verified_baseline',(entries,local,baseline,sp)),(b.summary,'verify_manifest',None),(b.prev,'motion_profile',motion(20)),(b.prev,'decode_gray_samples',[]),(b.prev,'require_video_tools',('ffmpeg','ffprobe')),(b.subprocess,'check_output','fixture ffmpeg\n')]:s.enter_context(patch.object(obj,name,return_value=val))
                s.enter_context(patch.object(b.dense.cache.acq,'paths',side_effect=lambda root,e:root/'media'/(e['video_id']+'.mp4')));s.enter_context(patch.object(b.dense.cache.acq,'run_lock',side_effect=lambda *_:contextlib.nullcontext()));s.enter_context(patch.object(b,'read_class_map',side_effect=lambda p:V if 'verb' in p.name else N));s.enter_context(patch.object(b,'read_actions',side_effect=lambda _,vid:[Action(vid,'a',0.,20.,'wash','cup',0,3)]));a=b.run(root);
                with patch.object(b.prev,"decode_gray_samples",side_effect=AssertionError("must resume")):self.assertEqual(a,b.run(root));
                self.assertIn("sequence",a["recognition"]);self.assertIn("temporal_only",a["recognition"]);self.assertIn("pareto",a);self.assertEqual(a['recognition']['eligible'],100);self.assertEqual(a['summary_comparison']['hybrid_task']['videos'],5);self.assertFalse(a['automatic_promotion']);(root/b.det.R/'detections_P21_01.json').write_text('{}')
                with self.assertRaises(ValueError):b.run(root)
if __name__=='__main__':unittest.main()
