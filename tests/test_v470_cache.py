import sys,unittest,copy,tempfile,json
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens import research_v470 as r
from test_v420_studio import prediction
from test_v400_intelligence import motion
class CacheTests(unittest.TestCase):
    def test_nms_classwise(self):
        a={'box':[0,0,.5,.5],'score':.8,'label':'cup'};b={**a,'score':.4};c={**a,'label':'knife'};self.assertEqual(r.nms([b,c,a]),[a,c]);self.assertEqual(r.iou(a['box'],b['box']),1)
    def test_proximity(self):
        h=[[.1,.1]]*21;self.assertGreater(r.proximity([0,0,.2,.2],[h]),.8);self.assertEqual(r.proximity([0,0,1,1],[h]),0);self.assertEqual(r.proximity([0,0,.2,.2],[]),0)
    def test_grid_reject(self):
        with self.assertRaises(ValueError):r.object_features([{'time':0,'objects':[]}],[{'time':1,'hands':[]}])
    def test_persistence(self):
        b={'box':[0,0,.2,.2],'score':.8,'label':'cup'};f=[{'time':i,'objects':[b]} for i in range(3)];h=[{'time':i,'hands':[[[.1,.1]]*21]} for i in range(3)];z=r.object_features(f,h);self.assertEqual(z[1]['objects'][0]['persistence'],1);self.assertEqual(r.audit_objects(f,h)['frames_with_near_objects'],3)
    def test_alias(self):self.assertIn('mug',r.aliases({1:{'key':'cup'}})[1])
    def test_classification(self):
        m=r.classification([0,0,1],[0,2,1]);self.assertAlmostEqual(m['accuracy'],2/3);self.assertAlmostEqual(m['macro_f1'],(2/3+1)/3);self.assertEqual(m['classes_union'],3)
    def test_sweep(self):
        records=[{'interval':list(x),'probabilities':prediction(i%3,3)} for i,x in enumerate(r.dense.cache.grid(20.,1.))];rows=r.dense.dense_rows(records,20.,motion(20));n={i:{'key':str(i)} for i in range(300)};f=[{'time':i,'objects':[]} for i in range(20)];before=copy.deepcopy(rows);a,b=r.sweep(rows,records,n,f);self.assertEqual(rows,before);self.assertEqual(a,r.dense.events(rows,'reference'));self.assertEqual(len(b),6);self.assertEqual((a,b),r.sweep(rows,records,n,f));self.assertTrue(all(x['events'][0]['start']==0 and x['events'][-1]['end']==20 for x in b.values()))
    def test_reference_tamper(self):
        records=[{'interval':list(x),'probabilities':prediction(1,3)} for x in r.dense.cache.grid(20.,1.)];rows=r.dense.dense_rows(records,20.,motion(20));rows[0]['reference']['confidence']=0
        with self.assertRaises(ValueError):r.sweep(rows,records,{i:{'key':str(i)} for i in range(300)},[])
    def test_score_wrong_sha(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'f.json';p.write_text('{}');
            with self.assertRaises(ValueError):r.score(Path(t),p,'bad',Path(t)/'out')
    def test_raw_nms_before_limit(self):
        from actionlens import raw_objects_v470 as raw
        z=raw.normalize({'boxes':[[0,0,5,5]]*15+[[5,5,10,10]],'scores':[.9]*15+[.8],'labels':[0]*16},['cup'],10,10);self.assertEqual(len(z),16);self.assertEqual(raw.variants(z)['t0.2_iou0.5_cap12'],2)
    def test_raw_invalid_label(self):
        from actionlens import raw_objects_v470 as raw
        with self.assertRaises(ValueError):raw.normalize({'boxes':[[0,0,5,5]],'scores':[.8],'labels':[1]},['cup'],10,10)
    def test_frozen_scoring_integration(self):
        from actionlens.epic_actions import Action
        from actionlens.training_cohort_v160 import write_report,file_digest
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);ann=root/r.ANNOTATION_REL;ann.parent.mkdir(parents=True);ann.write_text('fixture')
            w=root/'reports/v450/experiment';w.mkdir(parents=True);write_report(w/'plan.json',{'media_hashes':{'P30_101':'a'*64},'annotation_sha256':file_digest(ann)});r.prev.manifest(w)
            base=[{'start':0.,'end':10.,'verb_class':0,'noun_class':0,'confidence':.8}];candidate=[{'start':0.,'end':10.,'verb_class':1,'noun_class':0,'confidence':.7}]
            frozen=root/'frozen.json';write_report(frozen,{'status':'V470_FROZEN_DEVELOPMENT_NOT_SCORED','implementation':file_digest(Path(r.__file__)),'rules':r.RULES,'video_id':'P30_101','source_sha256':'a'*64,'duration':10.,'reference_events':base,'variants':{'x':{'events':candidate}}})
            gt=[Action('P30_101','a',0.,10.,'v','n',1,0)]
            with patch.object(r,'read_actions',return_value=gt):res=r.score(root,frozen,file_digest(frozen),root/'score.json')
            self.assertEqual(res['variants']['x']['correct'],res['eligible']);self.assertEqual(res['variants']['reference']['correct'],0);self.assertEqual(res['variants']['x']['action']['macro_f1'],1);self.assertFalse(res['independent_test'])
if __name__=='__main__':unittest.main()
