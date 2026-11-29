"""v0.9.1 evidence audit tests: prevent legacy-import confusion and stale artifacts."""
from __future__ import annotations
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'tests'))
from actionlens.evidence_v091 import EvidenceError, audit
from actionlens.epic_tsm_v080 import sha256_file
from actionlens.epic_selection_v090 import MODEL_NAME
from test_v090_epic_full_selector import fake_report
import run_epic_highlights_v090 as selection_pipeline


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
    def test_pending_before_full_summary(self):
        p=audit(self.root)
        self.assertEqual(p['status'],'PENDING_V090_SELECTION')
        self.assertFalse(p['ground_truth_used_for_selection'])
    def test_pending_strict_refuses_to_claim_success(self):
        with self.assertRaisesRegex(EvidenceError,'Cannot audit'):
            audit(self.root,require_complete=True)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'Needs FFmpeg')
class GeneratedEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.video=self.root/'P01_11.mp4'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i',
                        'testsrc2=size=128x72:rate=10:duration=20','-c:v','libx264','-preset',
                        'ultrafast','-pix_fmt','yuv420p','-an',str(self.video)],
                        check=True,timeout=30)
        self.ckpt=self.root/'weights/epic100/tsm_rgb.ckpt'
        self.ckpt.parent.mkdir(parents=True)
        self.ckpt.write_bytes(b'fake-checkpoint-v091-unit-test')
        self.report=fake_report(20)
        self.report['model']['checkpoint_sha256']=sha256_file(self.ckpt)
        events=[]
        for w in self.report['raw_windows']:
            events.append({'video_id':'P01_11','verb_class':w['verb_class'],
                           'noun_class':w['noun_class'], 'start':w['window_start'],
                           'end':min(20,w['window_start']+2),'confidence':w['confidence']})
        self.report['event_predictions']=events
        modeldir=self.root/'outputs/v080_epic_tsm'
        modeldir.mkdir(parents=True)
        self.pred=modeldir/'P01_11_tsm_windows.json'
        self.pred.write_text(json.dumps(self.report))
        det=modeldir/'P01_11_tsm_detections.jsonl'
        det.write_text(''.join(json.dumps(e)+'\n' for e in events))
        det.with_suffix('.jsonl.provenance.json').write_text(json.dumps({
            'source_kind':'MODEL_GENERATED_EPIC_100','video_id':'P01_11',
            'time_source':'MODEL_PREDICTED_INDEPENDENT_OF_ANNOTATION_BOUNDARIES',
            'checkpoint_sha256':sha256_file(self.ckpt), 'model_name':MODEL_NAME}))
        folder=self.root/'datasets/epic_kitchens/annotations_source';folder.mkdir(parents=True)
        for name,count in (('verb',97),('noun',300)):
            with (folder/f'EPIC_100_{name}_classes.csv').open('w') as f:
                f.write('id,key,instances,category\n')
                for i in range(count):f.write(f'{i},{name}{i},"[\'{name}{i}\']",general\n')
        self.out=self.root/'outputs/v090_epic_highlights'
        with mock.patch.object(selection_pipeline,'ROOT',self.root):
            selection_pipeline.select_and_export(self.pred,self.video,self.ckpt,self.out,render=False)
        self.diag=self.out/'P01_11_epic_highlights_diagnostics.json'
        self.json=self.out/'P01_11_epic_highlights.json'
    def test_model_and_selection_evidence_matches(self):
        r=audit(self.root)
        self.assertEqual(r['status'],'MODEL_OUTPUT_AND_SELECTION_MATCHED')
        self.assertEqual(r['source_windows'],10)
        self.assertEqual(r['predicted_actions'],10)
        self.assertEqual(r['video_label_status'],'UNIMPLEMENTED_UNKNOWN_VIDEO_CATEGORY')
    def test_legacy_import_status_is_rejected(self):
        data=json.loads(self.diag.read_text());data['release']='0.6.0';data['status']='EXTERNAL_EPIC_MODEL_OUTPUT_IMPORT_NOT_INFERENCE_VERIFIED'
        self.diag.write_text(json.dumps(data))
        with self.assertRaisesRegex(EvidenceError,'v0.9 EPIC pipeline'):audit(self.root)
    def test_modified_detections_are_rejected(self):
        f=self.pred.with_name('P01_11_tsm_detections.jsonl')
        f.write_text(f.read_text().replace('"confidence": 0.3','"confidence": 0.9',1))
        with self.assertRaises(ValueError):audit(self.root)
    def test_changed_weights_are_rejected(self):
        self.ckpt.write_bytes(b'changed weights')
        with self.assertRaisesRegex(EvidenceError,'checkpoint hash'):audit(self.root)
    def test_selection_file_tampering_is_rejected(self):
        data=json.loads(self.json.read_text());data['highlights'][0]['start']+=.5
        self.json.write_text(json.dumps(data))
        with self.assertRaisesRegex(EvidenceError,'deterministic'):audit(self.root)
    def test_class_labels_tampering_is_rejected(self):
        data=json.loads(self.json.read_text());data['actions'][0]['verb']='fabricated'
        self.json.write_text(json.dumps(data))
        with self.assertRaisesRegex(EvidenceError,'model-generated'):audit(self.root)
    def test_replaced_model_report_is_rejected(self):
        d=json.loads(self.pred.read_text());d['model']['full_video_processed']=False
        self.pred.write_text(json.dumps(d))
        with self.assertRaises(ValueError):audit(self.root)
    def test_strict_requires_mp4_and_comparison(self):
        with self.assertRaisesRegex(EvidenceError,'comparison'):audit(self.root,require_complete=True)
    def test_posthoc_source_consistency(self):
        r=audit(self.root)
        f=self.root/'reports/v090/P01_11_posthoc_comparison.json'
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps({'video_id':'P01_11','status':'EXPLORATORY_POSTHOC_ONE_VIDEO_ONLY',
             'model_checkpoint_sha256':sha256_file(self.ckpt),
             'comparison':[{'system':'v090_epic_model','selected_seconds':r['selected_seconds']}]}))
        q=audit(self.root)
        self.assertTrue(q['comparison_verified'])
        self.assertFalse(q['movie_verified'])
    def test_full_movie_and_posthoc(self):
        with mock.patch.object(selection_pipeline,'ROOT',self.root):
            selection_pipeline.select_and_export(self.pred,self.video,self.ckpt,self.out,render=True)
        r=audit(self.root)
        f=self.root/'reports/v090/P01_11_posthoc_comparison.json'
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps({'video_id':'P01_11','status':'EXPLORATORY_POSTHOC_ONE_VIDEO_ONLY',
             'model_checkpoint_sha256':sha256_file(self.ckpt),
             'comparison':[{'system':'v090_epic_model','selected_seconds':r['selected_seconds']}]}))
        q=audit(self.root,require_complete=True,verify_movie=True)
        self.assertEqual(q['status'],'COMPLETE_TECHNICAL_LINEAGE_VERIFIED_NOT_CHALLENGE_READY')
        self.assertTrue(q['movie_verified'])
        self.assertLessEqual(q['encoded_seconds'],3.002)
    def test_mp4_timing_diagnostics_tampering_is_rejected(self):
        with mock.patch.object(selection_pipeline,'ROOT',self.root):
            selection_pipeline.select_and_export(self.pred,self.video,self.ckpt,self.out,render=True)
        data=json.loads(self.diag.read_text());data['encoded_probe']['duration_seconds']=999
        self.diag.write_text(json.dumps(data))
        with self.assertRaisesRegex(EvidenceError,'Encoded diagnostics'):audit(self.root,verify_movie=True)
