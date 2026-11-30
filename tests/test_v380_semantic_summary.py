import copy,sys,unittest, tempfile, subprocess, shutil, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import semantic_summary_v380 as m
from actionlens import interaction_timeline_v360 as old
from actionlens.training_cohort_v160 import file_digest

def fixture(n=60):
    cells=[];rows=[]
    for i in range(n):
        p={'verb_class':i//4%5,'noun_class':i//4%7,'confidence':.7+(i%3)*.05}
        cells.append({'start':float(i),'end':float(i+1),**p,'motion':.3,'interaction':0.})
        rows.append({'start':float(i),'end':float(i+1),'center':i+.5,'reference':p,'candidate':dict(p),'motion':{'relative_lower_change':.03}})
    l={'duration':float(n),'media_sha256':'test','rows':rows,'summaries':{}}
    d={'duration':float(n),'media_sha256':'test','features':[{'time':i,'persistent_objects':int(4<=i<8),'support':.8 if 4<=i<8 else 0.} for i in range(n)],'episodes':[{'start':4.,'end':8.,'box':[.2,.2,.5,.5],'label':'cup'}],'summaries':{}}
    return cells,l,d
class V380Tests(unittest.TestCase):
    def test_alias(self):self.assertTrue(m.compatible('cup',2,{2:{'key':'mug','instances':['mug']}}))
    def test_no_substring(self):self.assertFalse(m.compatible('cup',2,{2:{'key':'cupboard'}}))
    def test_unknown_noun(self):self.assertFalse(m.compatible('cup',3,{}))
    def test_empty_label(self):self.assertFalse(m.compatible('',2,{}))
    def test_motion_only(self):
        _,l,d=fixture();self.assertTrue(all(x['interaction']==0 for x in m.features(l,d,'reference',{},'coherent_motion')))
    def test_fusion(self):
        _,l,d=fixture();self.assertTrue(any(x['interaction']>0 for x in m.features(l,d,'reference',{},'coherent_fused')))
    def test_semantic_mismatch(self):
        _,l,d=fixture();self.assertFalse(any(x['interaction'] for x in m.features(l,d,'reference',{1:{'key':'plate'}},'coherent_semantic')))
    def test_semantic_match(self):
        _,l,d=fixture();self.assertTrue(any(x['interaction'] for x in m.features(l,d,'reference',{1:{'key':'mug'}},'coherent_semantic')))
    def test_large_box_penalty(self):
        _,l,d=fixture();a=m.features(l,d,'reference',{},'coherent_fused');d['episodes'][0]['box']=[0,0,1,1];b=m.features(l,d,'reference',{},'coherent_fused');self.assertLess(sum(x['interaction'] for x in b),sum(x['interaction'] for x in a))
    def test_invalid_media(self):
        _,l,d=fixture();d['media_sha256']='other'
        with self.assertRaises(ValueError):m.features(l,d,'reference',{},'coherent_fused')
    def test_bad_episode(self):
        _,l,d=fixture();d['episodes'][0]['box']=[1,0,0,1]
        with self.assertRaises(ValueError):m.features(l,d,'reference',{},'coherent_fused')
    def test_coverage(self):
        c,_,_=fixture();r=m.optimize(c,60);self.assertLessEqual(r['selected_seconds'],9+1e-8);self.assertLess(r['unused_seconds'],1.)
    def test_deterministic(self):
        c,_,_=fixture();self.assertEqual(m.optimize(c,60),m.optimize(c,60))
    def test_no_mutation(self):
        c,l,d=fixture();before=copy.deepcopy((c,l,d));m.compare(l,d,{1:{'key':'cup'}});m.optimize(c,60);self.assertEqual((c,l,d),before)
    def test_overlapping_plan(self):
        c,_,_=fixture()
        with self.assertRaises(ValueError):m.structural(c,[{'start':1,'end':3},{'start':2,'end':4}],60)
    def test_over_budget(self):
        c,_,_=fixture()
        with self.assertRaises(ValueError):m.structural(c,[{'start':0,'end':10}],60)
    def test_missing_cell(self):
        c,_,_=fixture();c.pop(2)
        with self.assertRaises(ValueError):m.optimize(c,60)
    def test_nan(self):
        c,_,_=fixture();c[0]['motion']=math.nan
        with self.assertRaises(ValueError):m.optimize(c,60)
    def test_runs(self):
        c,_,_=fixture();s=m.structural(c,[{'start':0,'end':2},{'start':2,'end':3},{'start':6,'end':7}],60);self.assertEqual(s['continuous_runs'],2)
    def test_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'x').write_text('good');h=file_digest(p/'x');(p/'SHA256SUMS.txt').write_text(h+'  x\n');m.verify_manifest(p,{'x':h});(p/'x').write_text('bad')
            with self.assertRaises(ValueError):m.verify_manifest(p,{'x':h})
    def test_report_run_audit_and_tamper(self):
        from unittest.mock import patch
        from contextlib import nullcontext
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);_,l,d=fixture();vid='synthetic';local={vid:l};det={vid:d};entries={vid:{'media_sha256':'test'}};p37={'synthetic':True};v37=root/m.prev.R;target=v37/'experiment';target.mkdir(parents=True);old.write_json(v37/'plan.json',p37);old.write_json(target/'local_interactions.json',det);old.write_json(target/'report.json',{'plan_sha256':m.canonical_sha(p37)});hashes={x.name:file_digest(x) for x in target.iterdir()};(target/'SHA256SUMS.txt').write_text(''.join(f'{h}  {n}\n' for n,h in hashes.items()));ann=root/m.ANNOTATION_REL;ann.parent.mkdir(parents=True,exist_ok=True);ann.write_text('synthetic');vocabpath=root/'datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv';vocabpath.write_text('synthetic');sp={'annotation_sha256':file_digest(ann)};vocab={i:{'key':str(i)} for i in range(300)};vocab[1]={'key':'cup'};gt=[SimpleNamespace(video_id=vid,start=1.,end=5.)]
            with patch.object(m.prev,'verified_baseline',return_value=(entries,local,{},sp)),patch.object(m,'HASHES',hashes),patch.object(m,'V370_PLAN',m.canonical_sha(p37)),patch.object(m,'read_class_map',return_value=vocab),patch.object(m,'read_actions',return_value=gt),patch.object(m.old.cache.acq,'run_lock',return_value=nullcontext()):
                a=m.run(root,'run');b=m.run(root,'audit');self.assertEqual(a,b);self.assertEqual(len(a['aggregate']),4);self.assertFalse(a['automatic_promotion']);(root/m.OUT/'report.json').write_text('tampered')
                with self.assertRaises(ValueError):m.run(root,'audit')
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg missing')
    def test_audio_render(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);src=p/'original.mp4';dest=p/'summary.mp4';ff,fp=shutil.which('ffmpeg'),shutil.which('ffprobe');subprocess.run([ff,'-v','error','-f','lavfi','-i','color=c=blue:s=160x90:r=25','-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-t','12','-c:v','libx264','-c:a','aac',str(src)],check=True);h=file_digest(src);r=m.render_strict(src,dest,[{'start':1.,'end':1.9},{'start':4.,'end':4.9}],12,ff,fp);self.assertTrue(r['summary_has_audio']);self.assertLessEqual(r['actual_seconds'],1.8);self.assertEqual(file_digest(src),h)
            with self.assertRaises(ValueError):m.render_strict(src,dest,[{'start':1.,'end':2.}],12,ff,fp)
if __name__=='__main__':unittest.main()
