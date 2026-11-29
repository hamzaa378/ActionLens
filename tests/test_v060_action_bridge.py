import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.action_selection import select_epic_highlights,_free_pieces
from actionlens.generic_preview import select_generic_windows,GenericPreviewError
from actionlens.epic_bridge import load_epic_model_predictions,PredictionProvenanceError,package_epic_predictions


def mock_generic(full=True):
    return {'label_space':'KINETICS_400_NOT_EPIC_VERB_NOUN',
            'status':'GENERIC_PRETRAINED_VIDEO_INFERENCE_NOT_CHALLENGE_READY',
            'full_video_processed':full,'duration_seconds':20.0,
            'predictions':[{'start':0.0,'end':4.,'top1_confidence':.8,'top1_label':'cooking'},
                           {'start':2.,'end':6.,'top1_confidence':.9,'top1_label':'cooking'},
                           {'start':4.,'end':8.,'top1_confidence':.5,'top1_label':'making pizza'},
                           {'start':6.,'end':10.,'top1_confidence':.7,'top1_label':'making pizza'},
                           {'start':8.,'end':12.,'top1_confidence':.2,'top1_label':'knitting'},
                           {'start':10.,'end':14.,'top1_confidence':.75,'top1_label':'cooking'},
                           {'start':12.,'end':16.,'top1_confidence':.8,'top1_label':'cooking'},
                           {'start':14.,'end':18.,'top1_confidence':.95,'top1_label':'making pizza'},
                           {'start':16.,'end':20.,'top1_confidence':.6,'top1_label':'making pizza'}]}

class TestEPICSelection(unittest.TestCase):
    def test_empty(self):
        p=select_epic_highlights([],20)
        self.assertEqual(p['highlights'],[])
        self.assertEqual(p['budget_seconds'],3)
    def test_distinct(self):
        events=[{'start':float(i),'end':float(i+1),'confidence':.8,
                 'verb_class':i,'noun_class':i+1} for i in range(10)]
        p=select_epic_highlights(events,20)
        self.assertEqual(len(p['highlights']),3)
        self.assertEqual(p['selected_model_pair_count'],3)
    def test_limited_budget(self):
        p=select_epic_highlights([{'start':0,'end':15,'confidence':.9,'verb_class':0,'noun_class':2}],20)
        self.assertAlmostEqual(p['selected_seconds'],3)
        self.assertEqual(p['highlights'][0]['end'],3)
    def test_overlap(self):
        ev=[{'start':0,'end':3,'confidence':.6,'verb_class':0,'noun_class':0},
            {'start':1,'end':4,'confidence':.7,'verb_class':1,'noun_class':2}]
        r=select_epic_highlights(ev,30)
        h=r['highlights']
        self.assertTrue(all(a['end'] <= b['start']+1e-5 for a,b in zip(h,h[1:])))
        self.assertLessEqual(r['selected_seconds'],4.5)
    def test_nan_rejected(self):
        for bad in (math.nan,math.inf,-1):
            with self.assertRaises(ValueError):select_epic_highlights([],bad)
    def test_bad_confidence_rejected(self):
        with self.assertRaises(ValueError):
            select_epic_highlights([{'start':1,'end':2,'confidence':math.nan,'verb_class':0,'noun_class':0}],30)
    def test_duplicate_free_pieces(self):
        self.assertEqual(_free_pieces(0,8,[{'start':2,'end':3},{'start':5,'end':6}]),[(0,2),(3,5),(6,8)])
    def test_max_segments_guard(self):
        with self.assertRaises(ValueError):select_epic_highlights([],30,max_segments=0)
    def test_missing_fields(self):
        with self.assertRaises(ValueError):select_epic_highlights([{'start':0,'end':1}],30)

class TestGenericPreview(unittest.TestCase):
    def test_model_full_preview(self):
        result=select_generic_windows(mock_generic())
        self.assertTrue(result['input_complete'])
        self.assertTrue(result['highlights'])
        self.assertLessEqual(result['selected_seconds'],3.0001)
        self.assertEqual(result['status'],'GENERIC_KINETICS_PREVIEW_NOT_EPIC_ACTION_AWARE')
        self.assertTrue(all(a['end']<=b['start'] for a,b in zip(result['highlights'],result['highlights'][1:])))
    def test_partial_rejected(self):
        with self.assertRaisesRegex(GenericPreviewError,'partial'):
            select_generic_windows(mock_generic(full=False))
    def test_partial_explicit_debug(self):
        self.assertFalse(select_generic_windows(mock_generic(full=False),allow_partial_debug=True)['input_complete'])
    def test_fake_label_space(self):
        r=mock_generic();r['label_space']='EPIC_100'
        with self.assertRaises(GenericPreviewError):select_generic_windows(r)
    def test_fake_status(self):
        r=mock_generic();r['status']='GT'
        with self.assertRaises(GenericPreviewError):select_generic_windows(r)
    def test_bad_row_nan(self):
        r=mock_generic();r['predictions'][1]['top1_confidence']=math.nan
        with self.assertRaises(GenericPreviewError):select_generic_windows(r)
    def test_budget_reject(self):
        with self.assertRaises(ValueError):select_generic_windows(mock_generic(),ratio=.5)
    def test_no_rows(self):
        r=mock_generic();r['predictions']=[]
        with self.assertRaises(GenericPreviewError):select_generic_windows(r)

class TestEPICBridge(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.checkpoint_sha='a'*64
        self.path=self.root/'preds.jsonl'
        self.path.write_text(json.dumps({'video_id':'P01_11','verb_class':1,'noun_class':2,'start':.5,'end':2.5,'confidence':.8})+'\n')
        self.meta={'source_kind':'MODEL_GENERATED_EPIC_100','video_id':'P01_11',
                   'time_source':'MODEL_PREDICTED_INDEPENDENT_OF_ANNOTATION_BOUNDARIES',
                   'checkpoint_sha256':self.checkpoint_sha,'model_name':'test_model'}
        self.sidecar=self.path.with_suffix(self.path.suffix+'.provenance.json')
    def tearDown(self):self.tmp.cleanup()
    def _save(self):self.sidecar.write_text(json.dumps(self.meta))
    def _load(self):return load_epic_model_predictions(self.path,video_id='P01_11',duration=30,
                                               checkpoint_sha256=self.checkpoint_sha,model_name='test_model')
    def test_missing_provenance(self):
        with self.assertRaises(PredictionProvenanceError):self._load()
    def test_good_provenance(self):
        self._save();pred,meta=self._load()
        self.assertEqual(len(pred),1)
        self.assertEqual(meta['imported_file_sha256'],hashlib.sha256(self.path.read_bytes()).hexdigest())
    def test_bad_time_source(self):
        self.meta['time_source']='GROUND_TRUTH_ANNOTATIONS';self._save()
        with self.assertRaises(PredictionProvenanceError):self._load()
    def test_wrong_sha(self):
        self.meta['checkpoint_sha256']='0'*64;self._save()
        with self.assertRaises(PredictionProvenanceError):self._load()
    def test_invalid_sha_arg(self):
        self._save()
        with self.assertRaises(PredictionProvenanceError):load_epic_model_predictions(self.path,
                        video_id='P01_11',duration=30,checkpoint_sha256='nope',model_name='test_model')
    def test_gt_windows_rejected(self):
        self.path=self.root/'P01_11_gt_windows.csv'
        self.path.write_text('{}\n');self.sidecar=self.path.with_suffix(self.path.suffix+'.provenance.json');self._save()
        with self.assertRaises((PredictionProvenanceError,ValueError)):
            self._load()
    def test_outside_video(self):
        self._save()
        self.path.write_text(json.dumps({'video_id':'P01_11','verb_class':1,'noun_class':2,'start':10,'end':50,'confidence':.8})+'\n')
        with self.assertRaises(ValueError):self._load()
    def test_packaged_real_labels(self):
        verbs=self.root/'verbs.csv';nouns=self.root/'nouns.csv'
        verbs.write_text('id,key,instances,category\n1,cut,"[\'cut\']",action\n',encoding='utf8')
        nouns.write_text('id,key,instances,category\n2,carrot,"[\'carrot\']",object\n',encoding='utf8')
        rows=[{'video_id':'P01_11','verb_class':1,'noun_class':2,'start':.5,'end':2.5,'confidence':.8}]
        result=package_epic_predictions(rows,model_meta={},video_id='P01_11',duration=30,verb_classes=verbs,noun_classes=nouns)
        self.assertEqual(result['output']['actions'][0]['verb'],'cut')
        self.assertEqual(result['output']['actions'][0]['noun'],'carrot')
        self.assertEqual(result['output']['label'],'UNKNOWN')
    def test_outside_vocab(self):
        verbs=self.root/'verbs.csv';nouns=self.root/'nouns.csv'
        verbs.write_text('id,key,instances,category\n1,cut,"[\'cut\']",action\n')
        nouns.write_text('id,key,instances,category\n2,carrot,"[\'carrot\']",object\n')
        rows=[{'video_id':'P01_11','verb_class':1,'noun_class':42,'start':.5,'end':2.5,'confidence':.8}]
        with self.assertRaises(ValueError):
            package_epic_predictions(rows,model_meta={},video_id='P01_11',duration=30,verb_classes=verbs,noun_classes=nouns)

if __name__=='__main__':unittest.main()
