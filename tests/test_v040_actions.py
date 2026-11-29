from __future__ import annotations
import csv,json
from pathlib import Path
import sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens.epic_actions import (Action,read_actions,read_class_map,validate_action_classes,
   annotation_coverage,safe_intervals,interval_overlap,run_baseline_diagnostic)
from actionlens.action_eval import validate_predictions,temporal_iou,detection_metrics,load_predictions
from actionlens.action_windows import make_action_windows,write_window_csv
from actionlens.model_readiness import inspect_runtime


def fixtures(root:Path):
    folder=root/'datasets/epic_kitchens/annotations_source';folder.mkdir(parents=True)
    clshead='id,key,instances,category\n'
    (folder/'EPIC_100_verb_classes.csv').write_text(clshead+'0,take,"[\'take\']",move\n1,cut,"[\'cut\']",action\n',encoding='utf-8')
    (folder/'EPIC_100_noun_classes.csv').write_text(clshead+'2,plate,"[\'plate\']",object\n3,carrot,"[\'carrot\']",food\n',encoding='utf-8')
    cols='narration_id,participant_id,video_id,start_timestamp,stop_timestamp,narration,verb,verb_class,noun,noun_class\n'
    lines='P01_11_0,P01,P01_11,00:00:01.00,00:00:03.00,take plate,take,0,plate,2\n'
    lines+='P01_11_1,P01,P01_11,00:00:05.00,00:00:08.00,cut carrot,cut,1,carrot,3\n'
    (folder/'EPIC_100_validation.csv').write_text(cols+lines,encoding='utf-8')
    return folder


class ActionDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.folder=fixtures(self.root)
        self.acts=read_actions(self.folder/'EPIC_100_validation.csv','P01_11')
    def test_parse_actions(self):
        self.assertEqual(len(self.acts),2);self.assertEqual(self.acts[0].start,1.)
    def test_missing_video_returns_empty(self):
        self.assertEqual(read_actions(self.folder/'EPIC_100_validation.csv','P03_04'),[])
    def test_class_ids(self):
        verbs=read_class_map(self.folder/'EPIC_100_verb_classes.csv')
        nouns=read_class_map(self.folder/'EPIC_100_noun_classes.csv')
        validate_action_classes(self.acts,verbs,nouns)
    def test_unsafe_instance_literal_rejected(self):
        p=self.folder/'EPIC_100_verb_classes.csv'
        p.write_text('id,key,instances,category\n0,take,"__import__(\'os\').system(\'echo X\')",test\n')
        with self.assertRaises((ValueError,SyntaxError)):read_class_map(p)
    def test_duplicates_rejected(self):
        p=self.folder/'EPIC_100_verb_classes.csv'
        with p.open('a',encoding='utf-8') as fh:fh.write('0,take,"[\'take\']",move\n')
        with self.assertRaises(ValueError):read_class_map(p)
    def test_missing_columns_rejected(self):
        (self.folder/'EPIC_100_validation.csv').write_text('video_id,start_timestamp\nP01_11,00:00:00.00\n')
        with self.assertRaises(ValueError):read_actions(self.folder/'EPIC_100_validation.csv')
    def test_invalid_timestamp_rejected(self):
        p=self.folder/'EPIC_100_validation.csv'
        p.write_text(p.read_text().replace('00:00:03.00','00:00:00.00'))
        with self.assertRaises(ValueError):read_actions(p)
    def test_coverage_full(self):
        r=annotation_coverage(self.acts,[{'start':0,'end':4},{'start':4,'end':9}],10)
        self.assertEqual(r['covered_gt_actions'],2)
        self.assertEqual(r['distinct_pair_coverage'],1)
    def test_coverage_partial(self):
        r=annotation_coverage(self.acts,[{'start':2.5,'end':2.8}],10,min_overlap_ratio=.25)
        self.assertEqual(r['covered_gt_actions'],0) # 0.3 / 2.0 < threshold
    def test_duplicate_pairs(self):
        r=annotation_coverage(self.acts+[self.acts[0]],[{'start':1,'end':3}],10)
        self.assertEqual(r['distinct_gt_verb_noun_pairs'],2)
        self.assertEqual(r['covered_gt_actions'],2)
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):safe_intervals([{'start':1,'end':3},{'start':2,'end':5}],10)
    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):safe_intervals([{'start':-1,'end':1}],10)
        with self.assertRaises(ValueError):safe_intervals([{'start':0,'end':11}],10)
    def test_id_mismatch(self):
        p=self.root/'baseline.json';p.write_text(json.dumps({'video_id':'P03_01','highlights':[]}))
        with self.assertRaises(ValueError):run_baseline_diagnostic(self.root,'P01_11',p,10)
    def test_groundtruth_report(self):
        p=self.root/'baseline.json';p.write_text(json.dumps({'video_id':'P01_11','highlights':[{'start':1,'end':3}]}))
        report=run_baseline_diagnostic(self.root,'P01_11',p,10)
        self.assertEqual(report['annotation_coverage']['covered_gt_actions'],1)
        self.assertIn('No ML',report['warning'])
    def test_window_labels(self):
        rows=make_action_windows(self.acts,10,window=2,stride=2,min_gt_coverage=.5)
        self.assertEqual(rows[1]['label_status'],'GT_MATCH')
        self.assertEqual(rows[4]['label_status'],'UNLABELED_OR_BACKGROUND')
    def test_window_export(self):
        rows=make_action_windows(self.acts,10)
        p=self.root/'x'/'windows.csv';write_window_csv(rows,p)
        with p.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),len(rows))
    def test_window_rejects_multi_video(self):
        bad=Action('P02_02','n',1,2,'cut','carrot',1,3)
        with self.assertRaises(ValueError):make_action_windows(self.acts+[bad],10)
    def test_iou(self):
        self.assertAlmostEqual(temporal_iou((0,4),(2,6)),1/3)
        self.assertEqual(temporal_iou((0,1),(2,3)),0)
    def test_predict_validation(self):
        pred=[{'verb_class':0,'noun_class':2,'start':1,'end':3,'confidence':.99}]
        self.assertEqual(len(validate_predictions(pred,video_id='P01_11',duration=10)),1)
    def test_predict_confidence_rejected(self):
        pred=[{'verb_class':0,'noun_class':2,'start':1,'end':3,'confidence':1.8}]
        with self.assertRaises(ValueError):validate_predictions(pred,video_id='P01_11',duration=10)
    def test_prediction_duplicate_rejected(self):
        pred=[{'verb_class':0,'noun_class':2,'start':1,'end':3,'confidence':.8}]
        with self.assertRaises(ValueError):validate_predictions(pred*2,video_id='P01_11',duration=10)
    def test_prediction_wrong_id_rejected(self):
        pred=[{'video_id':'P02_02','verb_class':0,'noun_class':2,'start':1,'end':3,'confidence':.8}]
        with self.assertRaises(ValueError):validate_predictions(pred,video_id='P01_11',duration=10)
    def test_map_perfect(self):
        pred=[{'verb_class':a.verb_class,'noun_class':a.noun_class,'start':a.start,'end':a.end,'confidence':.9} for a in self.acts]
        self.assertEqual(detection_metrics(self.acts,pred)['mean_map'],1.)
    def test_map_empty(self):
        self.assertEqual(detection_metrics(self.acts,[])['mean_map'],0.)
    def test_map_extra_fp(self):
        pred=[{'verb_class':0,'noun_class':2,'start':0,'end':.5,'confidence':1},
              {'verb_class':0,'noun_class':2,'start':1,'end':3,'confidence':.5}]
        self.assertAlmostEqual(detection_metrics(self.acts,pred)['mean_map'],.25)
    def test_jsonl(self):
        p=self.root/'pred.jsonl'
        p.write_text(json.dumps({'verb_class':0,'noun_class':2,'start':1,'end':3,'confidence':.8})+'\n')
        self.assertEqual(len(load_predictions(p,'P01_11',10)),1)
    def test_check_model_readiness(self):
        report=inspect_runtime()
        self.assertFalse(report['ready_for_model_inference'])
        self.assertFalse(report['checkpoint_present'])

if __name__=='__main__':unittest.main()
