"""ActionLens v0.11.0 regression: no metric inflation or model/GT leakage."""
from __future__ import annotations
import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from test_v090_epic_full_selector import fake_report
from actionlens.epic_actions import Action
from actionlens.performance_v110 import (PerformanceEvidenceError,profile,evaluate,
                                          stats_csv,dashboard,_event_correctness)
import model_statistics_v110 as runner


def fixture(duration=20):
    rep=fake_report(duration)
    for idx,r in enumerate(rep['raw_windows']):
        v,n=r['verb_class'],r['noun_class'];s=r['confidence']
        tail=[(.08,70,18),(.06,71,19),(.04,72,20),(.02,73,21)]
        r['top5']=[{'verb_class':v,'noun_class':n,'confidence':s}]+[
            {'verb_class':x,'noun_class':y,'confidence':c} for c,x,y in tail]
    rep['model']['runtime_seconds']=5.0
    rep['event_predictions']=[{'video_id':'P01_11','verb_class':r['verb_class'],
      'noun_class':r['noun_class'],'confidence':r['confidence'],
      'start':r['window_start'],'end':min(duration,r['window_start']+2.)} for r in rep['raw_windows']]
    return rep


def groundtruth():
    return [Action('P01_11','n1',0,4,'verb0','noun0',0,0),
            Action('P01_11','n2',4,8,'verb2','noun2',2,2),
            Action('P01_11','n3',8,12,'verb4','noun4',4,4),
            Action('P01_11','n4',12,16,'verb6','noun6',6,6)]


class DescriptivePerformance(unittest.TestCase):
    def test_281_not_required_for_general_video(self):
        p=profile(fixture());self.assertEqual(p['source_windows'],10)
        self.assertFalse(p['annotations_loaded'])
        self.assertEqual(p['status'],'MODEL_ONLY_DESCRIPTIVE_STATISTICS_NO_ACCURACY')
    def test_score_counts_sum_to_windows(self):
        p=profile(fixture());self.assertEqual(sum(x['count'] for x in p['score_statistics']['score_histogram']),10)
    def test_score_percentiles_monotonic(self):
        s=profile(fixture())['score_statistics']
        self.assertLessEqual(s['p10_top1_score'],s['median_top1_score'])
        self.assertLessEqual(s['median_top1_score'],s['p90_top1_score'])
    def test_throughput_is_video_time_not_video_fps(self):
        p=profile(fixture());self.assertEqual(p['time_statistics']['video_seconds_per_wall_second'],4.)
        self.assertEqual(p['time_statistics']['wall_milliseconds_per_window'],500.)
    def test_runtime_missing_is_not_invented(self):
        r=fixture();del r['model']['runtime_seconds']
        self.assertIsNone(profile(r)['time_statistics']['wall_milliseconds_per_window'])
    def test_partial_inference_rejected(self):
        r=fixture();r['model']['full_video_processed']=False
        with self.assertRaises(ValueError):profile(r)
    def test_missing_top5_rejected(self):
        r=fixture();r['raw_windows'][0]['top5']=[r['raw_windows'][0]['top5'][0]]
        with self.assertRaises(PerformanceEvidenceError):profile(r)
    def test_duplicate_top5_rejected(self):
        r=fixture();r['raw_windows'][0]['top5'][2]=dict(r['raw_windows'][0]['top5'][1])
        with self.assertRaises(PerformanceEvidenceError):profile(r)
    def test_top5_probability_mass_over_one_rejected(self):
        r=fixture();r['raw_windows'][0]['top5'][1]['confidence']=.7
        with self.assertRaises(PerformanceEvidenceError):profile(r)
    def test_class_id_rejected(self):
        r=fixture();r['raw_windows'][0]['top5'][2]['noun_class']=300
        with self.assertRaises(PerformanceEvidenceError):profile(r)
    def test_nan_rejected(self):
        r=fixture();r['raw_windows'][0]['top5'][3]['confidence']=float('nan')
        with self.assertRaises(PerformanceEvidenceError):profile(r)
    def test_top1_score_mismatch_rejected(self):
        r=fixture();r['raw_windows'][0]['top5'][0]['confidence']-=.01
        with self.assertRaises(ValueError):profile(r)
    def test_model_source_remains_unchanged(self):
        r=fixture();before=copy.deepcopy(r);profile(r)
        self.assertEqual(before,r)
    def test_csv_and_html(self):
        p=profile(fixture());self.assertIn('mean_top1_score',stats_csv(p))
        h=dashboard(p)
        self.assertIn('<svg',h);self.assertIn('not accuracy',h.lower());self.assertNotIn('<script',h)
    def test_html_escapes_video_identifier(self):
        p=profile(fixture());p['video_id']='<img onerror=bad>'
        h=dashboard(p);self.assertNotIn('<img',h);self.assertIn('&lt;img',h)
    def test_scores_are_not_accuracy(self):
        p=profile(fixture());self.assertNotIn('accuracy',p['score_statistics'])
        self.assertIn('NOT model accuracy',' '.join(p['limitations']))

class AnnotatedPerformance(unittest.TestCase):
    def test_rates_and_skip_annotations(self):
        x=evaluate(fixture(),groundtruth())
        q=x['clip_midpoint_agreement']
        self.assertGreater(q['eligible_windows'],0)
        self.assertGreater(q['unannotated_windows'],0)
        self.assertIsNotNone(q['rates']['pair_correct'])
    def test_wrong_video_id_rejected(self):
        x=groundtruth();x[0]=Action('P01_01','n1',0,4,'verb0','noun0',0,0)
        with self.assertRaises(PerformanceEvidenceError):evaluate(fixture(),x)
    def test_missing_gt_rejected(self):
        with self.assertRaises(PerformanceEvidenceError):evaluate(fixture(),[])
    def test_temporal_iou_metrics_have_f1(self):
        x=evaluate(fixture(),groundtruth());z=x['temporal_detection']['per_iou']
        for row in z.values():
            self.assertTrue(0<=row['f1']<=1)
            self.assertEqual(row['tp']+row['fp'],len(fixture()['event_predictions']))
    def test_false_predictions_counted_as_fp(self):
        r=fixture()
        for p in r['event_predictions']:p['verb_class']=92
        z=evaluate(r,groundtruth())['temporal_detection']['per_iou']['0.1']
        self.assertEqual(z['tp'],0);self.assertEqual(z['fp'],10)
    def test_zero_event_predictions_still_valid(self):
        r=fixture();r['event_predictions']=[]
        z=evaluate(r,groundtruth())['temporal_detection']['per_iou']['0.1']
        self.assertEqual(z['tp'],0)
        self.assertEqual(z['fn'],4)
    def test_selective_prediction_reports_abstentions(self):
        x=evaluate(fixture(),groundtruth())
        rows=x['clip_midpoint_agreement']['selective_prediction_coverage_tradeoff']
        self.assertEqual(rows[0]['score_threshold'],0.0)
        self.assertEqual(rows[0]['retained_clips'],x['clip_midpoint_agreement']['eligible_windows'])
        self.assertTrue(all(a['retained_clips']>=b['retained_clips'] for a,b in zip(rows,rows[1:])))
    def test_no_confidence_interval_fabricated(self):
        x=evaluate(fixture(),groundtruth())
        self.assertIsNone(x['data_usage']['confidence_intervals'])
        self.assertEqual(x['data_usage']['independent_test_videos'],0)
    def test_temporal_consensus_is_not_deployed(self):
        x=evaluate(fixture(),groundtruth(),smoothed_events=[])
        self.assertTrue(x['optional_fixed_temporal_consensus_comparison']['not_deployed'])
    def test_no_groundtruth_data_leaks_into_model_profile(self):
        r=fixture();before=profile(r)
        evaluate(r,groundtruth())
        self.assertEqual(before,profile(r))
    def test_compare_highlights(self):
        x=evaluate(fixture(),groundtruth(),comparators={'baseline':[{'start':0,'end':2}]})
        self.assertIn('baseline',x['highlight_coverage'])
    def test_ambiguous_gt_midpoints_are_skipped(self):
        r=fixture(20);gt=groundtruth()
        gt.append(Action('P01_11','x',0,4,'unknown','unknown',20,20))
        q=evaluate(r,gt)['clip_midpoint_agreement']
        self.assertGreater(q['ambiguous_windows'],0)
    def test_calibration_gap_is_not_official_ece(self):
        q=evaluate(fixture(),groundtruth())['clip_midpoint_agreement']['confidence_reliability']
        self.assertIn('NOT validated',q['note'])
    def test_no_bad_model_mutation(self):
        r=fixture();before=copy.deepcopy(r)
        evaluate(r,groundtruth(),smoothed_events=[])
        self.assertEqual(r,before)

class PipelineAudit(unittest.TestCase):
    def test_profile_disk_outputs_and_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'outputs/v080_epic_tsm/P01_11_tsm_windows.json';p.parent.mkdir(parents=True)
            p.write_text(json.dumps(fixture()),encoding='utf8')
            ck=root/'weights/epic100/tsm_rgb.ckpt';ck.parent.mkdir(parents=True)
            ck.write_bytes(b'fixture checkpoint')
            with patch.object(runner,'sha256_file',return_value='a'*64):
                result=runner.compute(root)
                self.assertIn('MODEL_ONLY',result['status'])
                report=runner.audit(root)
                self.assertEqual(report['status'],'V110_PERFORMANCE_STATISTICS_REPRODUCIBLE')
                files=root/'reports/v110';(files/'P01_11_model_statistics.csv').write_text('forged')
                with self.assertRaisesRegex(ValueError,'CSV'):runner.audit(root)

if __name__=='__main__':unittest.main()
