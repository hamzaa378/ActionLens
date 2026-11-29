"""v0.12 fixed temporal candidates, non-oracle safety and multi-video protocol tests."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from test_v110_performance_statistics import fixture,groundtruth
from actionlens.temporal_refinement_v120 import (
    all_presets,temporal_consensus,FROZEN_PRESETS,TemporalRefinementError)
from actionlens.multivideo_eval_v120 import (
    verify_manifest,aggregate_per_video,MultiVideoProtocolError,METHODS)
import temporal_experiments_v120 as runner


def protocol():
    return {'protocol':'ACTIONLENS_V120_PREDECLARED_TEMPORAL_PRESETS',
      'frozen_before_scoring':True,'selection_rule':'NO_AUTOMATIC_PRESET_SELECTION',
      'training_participant_ids':['P50','P51'],
      'videos':[{'video_id':f'P{i:02d}_01','participant_id':f'P{i:02d}',
                 'inspection_status':'new_uninspected'} for i in range(1,6)]}


def scores():
    return [{'video_id':r['video_id'],'methods':{m:.20+i*.015+j*.02 for j,m in enumerate(METHODS)}}
            for i,r in enumerate(protocol()['videos'])]

class FrozenTemporalTests(unittest.TestCase):
    def test_full_report_generates_two_distinct_presets(self):
        p=all_presets(fixture())
        self.assertEqual(set(p),{x.name for x in FROZEN_PRESETS})
        self.assertTrue(all(x['status'].endswith('NOT_MODEL_TRAINING') for x in p.values()))
    def test_all_outputs_bounded_and_disjoint(self):
        for res in all_presets(fixture()).values():
            for a in res['candidate_events']:
                self.assertLess(a['start'],a['end']);self.assertLessEqual(a['end'],20)
            self.assertTrue(all(a['end']<=b['start'] for a,b in zip(res['candidate_events'],res['candidate_events'][1:])))
    def test_preset_counts_differ_but_no_selected_winner(self):
        p=runner.build_report(fixture(),'a'*64)
        self.assertFalse(p['automatic_model_or_preset_selection']);self.assertTrue(p['presets_locked_before_exploratory_scoring'])
    def test_no_annotation_access_in_model_only_build(self):
        with patch.object(runner,'read_actions',side_effect=AssertionError('GT leaked')):
            runner.build_report(fixture(),'a'*64)
    def test_original_report_unmodified(self):
        r=fixture();before=copy.deepcopy(r);all_presets(r);self.assertEqual(r,before)
    def test_partial_model_rejected(self):
        r=fixture();r['model']['full_video_processed']=False
        with self.assertRaises(ValueError):all_presets(r)
    def test_duplicate_top5_detected(self):
        r=fixture();r['raw_windows'][0]['top5'][3]=dict(r['raw_windows'][0]['top5'][2])
        with self.assertRaises(ValueError):all_presets(r)
    def test_invalid_scores_rejected(self):
        r=fixture();r['raw_windows'][0]['top5'][3]['confidence']=float('nan')
        with self.assertRaises(ValueError):all_presets(r)
    def test_bad_parameter_preset_rejected(self):
        from dataclasses import replace
        with self.assertRaises(TemporalRefinementError):temporal_consensus(fixture(),replace(FROZEN_PRESETS[0],minimum_joint_score=.9))
    def test_model_based_confidence_and_abstentions(self):
        for p in all_presets(fixture()).values():
            self.assertGreaterEqual(p['abstained_fraction'],0)
            self.assertLessEqual(p['abstained_fraction'],1)
            for x in p['candidate_events']:self.assertTrue(0<=x['confidence']<=1)
    def test_comparison_contains_all_five_iou_thresholds(self):
        r=fixture();base=runner.build_report(r,'a'*64);res=runner.comparison(r,base,groundtruth())
        self.assertIsNone(res['selected_method'])
        self.assertEqual(set(res['fixed_variants']),set(METHODS))
        self.assertEqual(len(res['fixed_variants'][METHODS[0]]['map_by_iou']),5)
    def test_comparison_not_heldout_and_no_fabricated_ci(self):
        x=runner.comparison(fixture(),runner.build_report(fixture(),'a'*64),groundtruth())
        self.assertEqual(x['status'],'EXPLORATORY_ONE_VIDEO_POSTHOC_NOT_HOLDOUT')
        self.assertIsNone(x['valid_confidence_intervals'])
    def test_mixed_groundtruth_rejected(self):
        r=fixture();gt=groundtruth();gt[0]=gt[0].__class__('wrong',gt[0].narration_id,gt[0].start,gt[0].end,gt[0].verb,gt[0].noun,gt[0].verb_class,gt[0].noun_class)
        with self.assertRaises(ValueError):runner.comparison(r,runner.build_report(r,'a'*64),gt)
    def test_html_escapes_video_id(self):
        e=runner.build_report(fixture(),'a'*64);e['video_id']='<img src=x>'
        out=runner.dashboard(e)
        self.assertNotIn('<img src=x>',out);self.assertIn('&lt;img',out)
    def test_dashboard_contains_no_results_without_gt(self):
        h=runner.dashboard(runner.build_report(fixture(),'a'*64))
        self.assertIn('No annotations loaded',h)
        self.assertNotIn('Internal mAP</th>',h)
    def test_recompute_audit_fails_on_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with patch.object(runner,'verified_model',return_value=(fixture(),'a'*64)):
                runner.run(root,'P01_11','model-only')
                result=runner.run(root,'P01_11','audit')
                self.assertIn('REPRODUCIBLE',result['status'])
                path=root/'reports/v120/P01_11_frozen_temporal_experiments.json'
                obj=json.loads(path.read_text());obj['baseline_event_count']+=1
                path.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):runner.run(root,'P01_11','audit')
    def test_no_replace_v090_outputs(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);protected=root/'outputs/v090_epic_highlights/keep.json';protected.parent.mkdir(parents=True)
            protected.write_text('old')
            with patch.object(runner,'verified_model',return_value=(fixture(),'a'*64)):
                runner.run(root,'P01_11','model-only')
            self.assertEqual(protected.read_text(),'old')

class MultiVideoTests(unittest.TestCase):
    def test_valid_manifest(self):self.assertEqual(len(verify_manifest(protocol())),5)
    def test_inspected_video_rejected(self):
        p=protocol();p['videos'][0]['video_id']='P01_11'
        with self.assertRaises(MultiVideoProtocolError):verify_manifest(p)
    def test_unlocked_protocol_rejected(self):
        p=protocol();p['frozen_before_scoring']=False
        with self.assertRaises(MultiVideoProtocolError):verify_manifest(p)
    def test_winner_selection_rejected(self):
        p=protocol();p['selection_rule']='MAXIMIZE_F1'
        with self.assertRaises(MultiVideoProtocolError):verify_manifest(p)
    def test_training_participant_overlap_rejected(self):
        p=protocol();p['training_participant_ids']=['P01','P60']
        with self.assertRaises(MultiVideoProtocolError):verify_manifest(p)
    def test_five_videos_same_participant_rejected(self):
        p=protocol()
        p['videos']=[{'video_id':f'P01_{i:02d}','participant_id':'P01','inspection_status':'new_uninspected'} for i in range(5)]
        with self.assertRaises(MultiVideoProtocolError):verify_manifest(p)
    def test_absent_training_participants_rejected(self):
        p=protocol();p['training_participant_ids']=[]
        with self.assertRaises(MultiVideoProtocolError):verify_manifest(p)
    def test_bootstrap_is_deterministic_and_clustered(self):
        a=aggregate_per_video(protocol(),scores(),bootstrap_repetitions=200)
        b=aggregate_per_video(protocol(),scores(),bootstrap_repetitions=200)
        self.assertEqual(a,b);self.assertEqual(a['participant_groups'],5)
        self.assertIsNone(a['selected_method'])
        self.assertEqual(set(a['clustered_95pct_percentile_intervals']),set(METHODS[1:]))
    def test_missing_variant_rejected(self):
        r=scores();del r[0]['methods'][METHODS[1]]
        with self.assertRaises(MultiVideoProtocolError):aggregate_per_video(protocol(),r,bootstrap_repetitions=200)
    def test_extra_video_rejected(self):
        r=scores();r.append(dict(r[0]))
        with self.assertRaises(MultiVideoProtocolError):aggregate_per_video(protocol(),r,bootstrap_repetitions=200)
    def test_not_independent_windows_confidence_interval(self):
        a=aggregate_per_video(protocol(),scores(),bootstrap_repetitions=200)
        self.assertIn('CLUSTERED',a['status'])
        self.assertTrue(any('not independently authenticated' in s for s in a['notes']))
    def test_malformed_nan_metric_rejected(self):
        r=scores();r[0]['methods'][METHODS[0]]=float('nan')
        with self.assertRaises(MultiVideoProtocolError):aggregate_per_video(protocol(),r,bootstrap_repetitions=200)

if __name__=='__main__':unittest.main()
