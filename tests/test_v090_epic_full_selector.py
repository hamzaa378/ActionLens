"""v0.9.0 real architecture independent regression: no GT leakage, strict budgets."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from actionlens.epic_selection_v090 import (
    MODEL_NAME, EPICSelectionError, validate_full_windows, select_epic_diverse)
from actionlens.pretrained_video import bounded_windows
from actionlens.action_eval import validate_predictions
from actionlens.epic_bridge import PredictionProvenanceError
from actionlens.epic_tsm_v080 import sha256_file
import run_epic_highlights_v090 as pipeline


def fake_report(duration=60, *, full=True, first=0):
    intervals=bounded_windows(duration,window=4,stride=2,max_windows=0)
    rows=[]
    for idx,(a,b) in enumerate(intervals):
        verb=(idx%7);noun=(idx%13)
        score=round(.3+.08*(idx%6),8)
        rows.append({'video_id':'P01_11','window_index':idx,
             'window_start':a,'window_end':b,
             'verb_class':verb,'noun_class':noun,'confidence':score,
             'top5':[{'verb_class':verb,'noun_class':noun,'confidence':score}]})
    if not full:rows=rows[:8]
    return {'status':'MODEL_INFERENCE_COMPLETED_EPIC_LABELS',
        'model':{'model_name':MODEL_NAME,'checkpoint_sha256':'a'*64,
                 'video_duration':duration,'full_video_processed':full,
                 'window_seconds':4,'stride_seconds':2,'window_count':len(rows)},
        'raw_windows':rows,'event_predictions':[]}


class SelectionTests(unittest.TestCase):
    def test_full_validation(self):
        r,d,full=validate_full_windows(fake_report())
        self.assertTrue(full)
        self.assertEqual(len(r),30)
        self.assertEqual(d,60)
    def test_partial_video_rejected(self):
        with self.assertRaisesRegex(EPICSelectionError,'FULL|full|pilot'):
            select_epic_diverse(fake_report(full=False))
    def test_partial_debug_only(self):
        r,_,full=validate_full_windows(fake_report(full=False),allow_partial_debug=True)
        self.assertEqual(len(r),8);self.assertFalse(full)
    def test_input_must_be_epic(self):
        r=fake_report();r['status']='GENERIC_PRETRAINED_VIDEO_INFERENCE_NOT_CHALLENGE_READY'
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_model_id_mismatch(self):
        r=fake_report();r['model']['model_name']='torchvision_r3d18_kinetics400_v1'
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_digest_malformed(self):
        r=fake_report();r['model']['checkpoint_sha256']='short'
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_missing_window(self):
        r=fake_report();r['raw_windows'].pop()
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_swapped_window(self):
        r=fake_report();r['raw_windows'][1]['window_index']=4
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_modified_timestamp(self):
        r=fake_report();r['raw_windows'][1]['window_end']=8.
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_out_of_bounds_verb(self):
        r=fake_report();r['raw_windows'][0]['verb_class']=97
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_out_of_bounds_noun(self):
        r=fake_report();r['raw_windows'][0]['noun_class']=300
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_nan_confidence(self):
        r=fake_report();r['raw_windows'][0]['confidence']=float('nan')
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_top1_mismatch(self):
        r=fake_report();r['raw_windows'][0]['top5'][0]['noun_class']=17
        with self.assertRaises(EPICSelectionError):validate_full_windows(r)
    def test_budget_full_and_no_overlap(self):
        s=select_epic_diverse(fake_report(),reserve_seconds=.25)
        self.assertLessEqual(s['selected_seconds'],9.0-.25+.00015)
        self.assertAlmostEqual(s['selected_seconds'],8.75,places=4)
        self.assertEqual(s['label_space'],'EPIC100_VERB_NOUN_MODEL_PREDICTED')
        self.assertGreater(s['distinct_predicted_pairs_in_selection'],1)
        self.assertTrue(all(a['end']<=b['start']+.0001 for a,b in zip(s['highlights'],s['highlights'][1:])))
    def test_reproducible_selection(self):
        self.assertEqual(select_epic_diverse(fake_report()),select_epic_diverse(fake_report()))
    def test_fractional_duration(self):
        s=select_epic_diverse(fake_report(561.536))
        self.assertLessEqual(s['selected_seconds'],561.536*.15-.25+.00015)
        self.assertGreater(s['selected_seconds'],80)
    def test_repetition_tolerated(self):
        r=fake_report()
        for w in r['raw_windows']:
            w['verb_class']=1;w['noun_class']=2
            w['top5'][0].update(verb_class=1,noun_class=2)
        s=select_epic_diverse(r)
        self.assertGreater(s['selected_seconds'],8.0)
        self.assertEqual(s['distinct_predicted_pairs_in_selection'],1)
    def test_bad_ratio(self):
        with self.assertRaises(ValueError):select_epic_diverse(fake_report(),ratio=.4)
    def test_bad_reserve(self):
        with self.assertRaises(EPICSelectionError):select_epic_diverse(fake_report(),reserve_seconds=100)
    def test_partial_selection_explicit_debug(self):
        s=select_epic_diverse(fake_report(full=False),allow_partial_debug=True)
        self.assertFalse(s['complete_source'])
    def test_eight_window_pilot_without_full_video_flag_is_rejected(self):
        pilot=fake_report(561.536,full=False)
        self.assertEqual(len(pilot['raw_windows']),8)
        with self.assertRaisesRegex(EPICSelectionError,'pilot|FULL|full'):
            select_epic_diverse(pilot)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name)
        self.video=self.root/'P01_11.mp4'
        self.checkpoint=self.root/'tsm_rgb.ckpt'
        self.checkpoint.write_bytes(b'unit-test-checkpoint-data-not-a-real-checkpoint')
        self.report=fake_report(20)
        self.report['model']['checkpoint_sha256']=sha256_file(self.checkpoint)
        self.modeldir=self.root/'model';self.modeldir.mkdir()
        self.predict=self.modeldir/'P01_11_tsm_windows.json'
        events=[]
        for i,row in enumerate(self.report['raw_windows']):
            a=row['window_start'];b=min(20,a+2)
            events.append({'video_id':'P01_11','verb_class':row['verb_class'],'noun_class':row['noun_class'],
                           'start':a,'end':b,'confidence':row['confidence']})
        self.report['event_predictions']=events
        self.predict.write_text(json.dumps(self.report))
        det=self.modeldir/'P01_11_tsm_detections.jsonl'
        det.write_text(''.join(json.dumps(x)+'\n' for x in events))
        (self.modeldir/'P01_11_tsm_detections.jsonl.provenance.json').write_text(json.dumps({
            'source_kind':'MODEL_GENERATED_EPIC_100','video_id':'P01_11',
            'time_source':'MODEL_PREDICTED_INDEPENDENT_OF_ANNOTATION_BOUNDARIES',
            'checkpoint_sha256':sha256_file(self.checkpoint),'model_name':MODEL_NAME}))
        source=self.root/'datasets/epic_kitchens/annotations_source';source.mkdir(parents=True)
        for name,count in (('verb',97),('noun',300)):
            path=source/f'EPIC_100_{name}_classes.csv'
            with path.open('w',encoding='utf8') as out:
                out.write('id,key,instances,category\n')
                for i in range(count):out.write(f'{i},{name}{i},"[\'{name}{i}\']",general\n')
        self.out=self.root/'outputs/v090_epic_highlights'
    def call(self,render=False):
        with mock.patch.object(pipeline,'ROOT',self.root):
            return pipeline.select_and_export(self.predict,self.video,self.checkpoint,self.out,render=render)
    def test_checkpoint_identity_mismatch_blocks(self):
        self.checkpoint.write_bytes(b'changed')
        with self.assertRaisesRegex(EPICSelectionError,'Checkpoint'):
            self.call()
    def test_provenance_tampering_blocks(self):
        file=self.modeldir/'P01_11_tsm_detections.jsonl.provenance.json'
        data=json.loads(file.read_text());data['source_kind']='GROUND_TRUTH'
        file.write_text(json.dumps(data))
        with self.assertRaises(PredictionProvenanceError):self.call()
    def test_incomplete_model_blocks_before_decoding(self):
        d=json.loads(self.predict.read_text());d['model']['full_video_processed']=False
        self.predict.write_text(json.dumps(d))
        with self.assertRaises(EPICSelectionError):self.call()
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'Needs FFmpeg')
    def test_full_video_select_and_render_with_real_ffmpeg(self):
        cmd=['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i',
             'testsrc2=size=128x72:rate=10:duration=20',
             '-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p','-an',str(self.video)]
        subprocess.run(cmd,check=True,timeout=30)
        s=self.call(render=False)
        self.assertIsNone(s['mp4'])
        self.assertEqual(json.loads(Path(s['output']).read_text())['label'],'UNKNOWN_VIDEO_CATEGORY')
        self.assertEqual(len(json.loads(Path(s['output']).read_text())['actions']),len(self.report['event_predictions']))
        t=self.call(render=True)
        self.assertTrue(Path(t['mp4']).is_file())
        info=json.loads(Path(t['diagnostics']).read_text())
        self.assertLessEqual(info['encoded_probe']['duration_seconds'],3.002)
        self.assertEqual(info['model_window_count'],10)
