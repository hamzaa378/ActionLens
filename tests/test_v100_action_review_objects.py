"""v0.10 scope tests: never fake bounding boxes, no GT-based labels."""
from __future__ import annotations
import copy
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from test_v090_epic_full_selector import fake_report
from actionlens.action_review_v100 import ActionReviewError, build_review, bins_csv, review_html
from actionlens.object_labels_v100 import (ObjectLabelError, build_object_index,
         objects_csv, build_highlight_captions, captions_srt, objects_html_section)
import render_labeled_highlights_v100 as renderer


def _fake(duration=20,*,partial=False):
    report=fake_report(duration,full=not partial)
    events=[]
    for w in report['raw_windows']:
        events.append({'video_id':'P01_11','verb_class':w['verb_class'],
                       'noun_class':w['noun_class'],'start':w['window_start'],
                       'end':min(duration,w['window_start']+2.),
                       'confidence':w['confidence']})
    report['event_predictions']=events
    return report

V={i:{'key':f'verb_{i}'} for i in range(97)}
N={i:{'key':f'object_{i}'} for i in range(300)}
V[0]={'key':'wash'}
N[0]={'key':'plate'}

class ReviewV100Tests(unittest.TestCase):
    def test_full_model_review_has_model_only_status(self):
        data=build_review(_fake(),V,N)
        self.assertFalse(data['ground_truth_used'])
        self.assertEqual(data['status'],'MODEL_ONLY_TEMPORAL_DIAGNOSTIC_NOT_CHALLENGE_READY')
        self.assertTrue(data['video_family_hypothesis']['unknown_official_class_vocabulary'])
        self.assertEqual(data['metrics']['grid_bins'],20)
    def test_partial_pilot_cannot_produce_full_review(self):
        with self.assertRaises(ValueError): build_review(_fake(partial=True),V,N)
    def test_missing_vocab_fails(self):
        with self.assertRaises(ActionReviewError):build_review(_fake(),V,{0:'plate'})
    def test_unordered_top5_rejected(self):
        r=_fake();r['raw_windows'][0]['top5']=[
          {'verb_class':r['raw_windows'][0]['verb_class'],
           'noun_class':r['raw_windows'][0]['noun_class'],'confidence':.3},
          {'verb_class':2,'noun_class':3,'confidence':.7}]
        with self.assertRaises(ActionReviewError):build_review(r,V,N)
    def test_duplicate_top5_rejected(self):
        r=_fake();r['raw_windows'][0]['top5'].append(dict(r['raw_windows'][0]['top5'][0]))
        with self.assertRaises(ActionReviewError):build_review(r,V,N)
    def test_invalid_grid_resolution_rejected(self):
        with self.assertRaises(ActionReviewError):build_review(_fake(),V,N,bin_seconds=.1)
    def test_csv_grid_header(self):
        rows=list(csv.reader(bins_csv(build_review(_fake(),V,N)).splitlines()))
        self.assertEqual(len(rows),21)
        self.assertEqual(rows[0][0],'start_seconds')
    def test_html_cannot_inject_class_key(self):
        vocab=copy.deepcopy(V);vocab[0]['key']='<script>x</script>'
        doc=review_html(build_review(_fake(),vocab,N))
        self.assertNotIn('<script>',doc)
        self.assertIn('ActionLens',doc)
    def test_no_automatic_final_video_label(self):
        r=build_review(_fake(),V,N)
        self.assertIn('UNOFFICIAL',r['video_family_hypothesis']['status'])

class ObjectsV100Tests(unittest.TestCase):
    def setUp(self):
        self.report=_fake()
        self.highlights=[{'start':0.0,'end':4.0,'importance':.9},
                         {'start':8.0,'end':10.0,'importance':.5}]
    def test_object_index_covers_every_top1_noun(self):
        out=build_object_index(self.report,N,self.highlights)
        self.assertEqual(out['status'],'EPIC_MODEL_NOUN_LABELS_NOT_OBJECT_DETECTION')
        self.assertEqual(sum(r['top1_windows'] for r in out['all_predicted_nouns']),10)
        self.assertEqual(len({r['noun_class'] for r in out['all_predicted_nouns']}),10)
        self.assertIsNone(out['spatial_bounding_boxes'])
        self.assertFalse(out['bounding_boxes_supported'])
    def test_object_index_tracks_highlight_presence(self):
        out=build_object_index(self.report,N,self.highlights)
        first=next(x for x in out['all_predicted_nouns'] if x['noun_class']==0)
        self.assertGreater(first['seconds_overlapping_highlights'],0)
        self.assertTrue(first['seen_in_highlights'])
    def test_object_index_requires_complete_video(self):
        with self.assertRaises(ValueError):build_object_index(_fake(partial=True),N,self.highlights)
    def test_object_index_rejects_missing_vocab(self):
        with self.assertRaises(ObjectLabelError):build_object_index(self.report,{0:'plate'},self.highlights)
    def test_object_index_rejects_overlapping_highlights(self):
        with self.assertRaises(ValueError):build_object_index(self.report,N,[
           {'start':0,'end':6},{'start':5,'end':9}])
    def test_object_csv_has_every_label(self):
        idx=build_object_index(self.report,N,self.highlights)
        rows=list(csv.DictReader(objects_csv(idx).splitlines()))
        self.assertEqual(len(rows),idx['distinct_top1_nouns'])
        self.assertIn('object_label',rows[0])
    def test_object_html_escapes_untrusted_label(self):
        mapping=copy.deepcopy(N);mapping[0]['key']='<img src=x onerror=alert(1)>'
        html=objects_html_section(build_object_index(self.report,mapping,self.highlights))
        self.assertNotIn('<img',html)
        self.assertIn('&lt;img',html)
    def test_srt_uses_relative_highlight_time(self):
        captions=build_highlight_captions(self.report,self.highlights,V,N)
        self.assertTrue(captions['captions'])
        self.assertEqual(captions['captions'][0]['start'],0.0)
        self.assertEqual(captions['captions'][0]['text'],'Action: wash | Object: plate')
        self.assertIn('00:00:00,000 --> 00:00:02,000',captions_srt(captions))
        self.assertLessEqual(captions['captions'][-1]['end'],6.0001)
    def test_captions_enforce_no_bbox(self):
        c=build_highlight_captions(self.report,self.highlights,V,N)
        self.assertIn('NOT_BOUNDING_BOXES',c['status'])
        self.assertFalse(c['uses_ground_truth'])
    def test_captions_reject_partial_inference(self):
        with self.assertRaises(ValueError):build_highlight_captions(_fake(partial=True),self.highlights,V,N)
    def test_captions_reject_missing_vocab(self):
        with self.assertRaises(ObjectLabelError):build_highlight_captions(self.report,self.highlights,V,{0:'plate'})
    def test_low_confidence_events_not_on_video(self):
        r=_fake()
        for e in r['event_predictions']:e['confidence']=.001
        captions=build_highlight_captions(r,self.highlights,V,N)
        self.assertEqual(captions['caption_count'],0)
        self.assertEqual(captions_srt(captions),'')
    def test_close_tail_events_overlap_resolved_for_captions(self):
        r=_fake()
        r['event_predictions'][-2]['end']=19.5
        r['event_predictions'][-1]['start']=18.5
        caps=build_highlight_captions(r,[{'start':16,'end':20}],V,N)
        self.assertTrue(caps['captions'])
        self.assertTrue(all(x['end']<=y['start'] for x,y in zip(caps['captions'],caps['captions'][1:])))
    def test_input_event_overlap_is_not_applied_to_video_selection(self):
        r=_fake(); before=copy.deepcopy(r)
        build_highlight_captions(r,self.highlights,V,N)
        self.assertEqual(r,before)
    def test_invalid_event_class_is_rejected(self):
        r=_fake();r['event_predictions'][0]['noun_class']=300
        with self.assertRaises(ObjectLabelError):build_highlight_captions(r,self.highlights,V,N)
    def test_no_unknown_object_fabricated_when_no_events(self):
        r=_fake();r['event_predictions']=[]
        with self.assertRaises(ObjectLabelError):build_highlight_captions(r,self.highlights,V,N)

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'Requires FFmpeg')
class VideoOverlaySmoke(unittest.TestCase):
    def test_distinct_labeled_mp4_keeps_input_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);folder=root/'outputs/v100_object_labels';folder.mkdir(parents=True)
            source=root/'outputs/v090_epic_highlights/P01_11_epic_highlights.mp4'
            source.parent.mkdir(parents=True)
            # Original source video 20s, accepted excerpt 2s < 15%=3s.
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i',
               'testsrc2=size=128x72:rate=10:duration=2','-c:v','libx264','-preset',
               'ultrafast','-pix_fmt','yuv420p','-an',str(source)],check=True,timeout=30)
            first=source.read_bytes()
            model=_fake(20)
            p=root/'outputs/v080_epic_tsm/P01_11_tsm_windows.json';p.parent.mkdir(parents=True)
            p.write_text(json.dumps(model))
            (folder/'P01_11_labeled_preview.srt').write_text(
                  '1\n00:00:00,000 --> 00:00:02,000\nAction: wash | Object: plate\n',encoding='utf8')
            (folder/'P01_11_highlight_captions.json').write_text(json.dumps({
                'status':'MODEL_PREDICTED_ACTION_OBJECT_CAPTIONS_NOT_BOUNDING_BOXES',
                'caption_count':1,'captions':[{'text':'Action: wash | Object: plate'}]}))
            with patch.object(renderer,'audit',return_value={'status':'test fixture'}):
                result=renderer.render(root)
            self.assertIn('VERIFIED',result['status'])
            self.assertTrue((folder/'P01_11_labeled_preview.mp4').is_file())
            self.assertEqual(first,source.read_bytes())
            self.assertLess(result['labeled_video_probe']['duration_seconds'],3.002)
            self.assertFalse(result['bounding_boxes'])
