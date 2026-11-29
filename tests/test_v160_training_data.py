"""v0.16: official train-only cohort, immutable provenance, one-at-a-time inference."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from actionlens.training_cohort_v160 import (
    CohortError, ANNOTATION_REL, OUT_REL, DRAFT_REL, LOCK_REL, PROTOCOL_REL,
    training_catalog, local_media, draft_cohort, lock_cohort, load_lock,
    audit_cohort, freeze_v150_protocol, write_report, read_json)
from test_v150_train_reranker import sample
import training_data_v160 as runner

CK='b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c'

class CohortFixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        ann=self.root/ANNOTATION_REL;ann.parent.mkdir(parents=True)
        self.annotation=ann
        self._metadata()
        ckpt=self.root/'weights/epic100/tsm_rgb.ckpt';ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b'fake-checkpoint-content-not-real-weights')

    def _metadata(self,include_p01=True):
        lines=['narration_id,participant_id,video_id,verb_class,noun_class']
        if include_p01:lines.append('P01_11_0,P01,P01_11,1,2')
        for pid in range(2,8):
            lines.extend([f'P{pid:02d}_01_0,P{pid:02d},P{pid:02d}_01,1,2',
                          f'P{pid:02d}_02_0,P{pid:02d},P{pid:02d}_02,2,5'])
        self.annotation.write_text('\n'.join(lines)+'\n',encoding='utf8')

    def video(self,vid):
        path=self.root/f'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/{vid[:3]}/videos/{vid}.MP4'
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'video-placeholder-not-real-video')
        return path

    def locked(self):
        draft_cohort(self.root)
        return lock_cohort(self.root)

    def reports(self):
        for i in range(2,7):
            vid=f'P{i:02d}_01'
            r=sample(vid)
            r['model']['checkpoint_sha256']=load_lock(self.root)['checkpoint_sha256']
            r['model']['model_name']='OFFICIAL_EPIC100_TSM_RGB_STRICT_WEIGHTS_ONLY'
            r['model']['source']={'remote':'https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM.git',
                                  'commit':'e8e1a791944305c33adef09a966c51c0dfef0d38'}
            r['model']['preprocessing']={'frames':8,'center_crop':224,'short_side':256,
                  'mean':[.485,.456,.406],'std':[.485,.456,.406]}
            path=self.root/OUT_REL/(vid+'_tsm_windows.json')
            write_report(path,r)

class CatalogTests(CohortFixture):
    def test_01_catalog_only_train(self):
        c=training_catalog(self.root)
        self.assertEqual(len(c['participants']),6);self.assertEqual(len(c['videos']),12)
        self.assertNotIn('P01_11',c['videos'])
    def test_02_disallows_bad_ids(self):
        self.annotation.write_text('participant_id,video_id\nP02,../../P02_01\n',encoding='utf8')
        with self.assertRaises(CohortError):training_catalog(self.root)
    def test_03_disallows_incorrect_participant(self):
        self.annotation.write_text('participant_id,video_id\nP02,P03_01\n',encoding='utf8')
        with self.assertRaises(CohortError):training_catalog(self.root)
    def test_04_missing_metadata(self):
        self.annotation.unlink()
        with self.assertRaises(CohortError):training_catalog(self.root)
    def test_05_missing_csv_headers(self):
        self.annotation.write_text('video_id,verb_class\nP02_01,1\n')
        with self.assertRaises(CohortError):training_catalog(self.root)
    def test_06_train_val_overlap(self):
        path=self.annotation.with_name('EPIC_100_validation.csv')
        path.write_text('video_id\nP02_01\n')
        with self.assertRaises(CohortError):training_catalog(self.root)
    def test_07_disallows_all_p01(self):
        self.annotation.write_text('participant_id,video_id\nP01,P01_11\n')
        with self.assertRaises(CohortError):training_catalog(self.root)
    def test_08_empty_video(self):
        path=self.video('P02_01');path.write_bytes(b'')
        self.assertIsNone(local_media(self.root,'P02_01'))
    def test_09_video_in_expected_layout(self):
        path=self.video('P02_01')
        self.assertEqual(local_media(self.root,'P02_01'),path)
    def test_10_draft_determinism(self):
        a=draft_cohort(self.root);b=draft_cohort(self.root)
        self.assertEqual(a,b)
        self.assertEqual([r['participant_id'] for r in a['train']],['P02','P03','P04'])
        self.assertEqual([r['participant_id'] for r in a['development']],['P05','P06'])
    def test_11_local_video_preferred(self):
        self.video('P02_02');a=draft_cohort(self.root)
        self.assertEqual(a['train'][0]['video_id'],'P02_02')
    def test_12_draft_never_contains_action_ground_truth(self):
        d=draft_cohort(self.root)
        self.assertNotIn('verb_class',json.dumps(d))
        self.assertNotIn('noun_class',json.dumps(d))
    def test_13_uninspected_participants(self):
        self.assertTrue(all(r['participant_id']!='P01' for r in draft_cohort(self.root)['train']))

class LockTests(CohortFixture):
    def test_14_locks_cohort(self):
        c=self.locked();self.assertEqual(c['status'],'COHORT_LOCKED_BEFORE_INFERENCE')
        self.assertEqual(load_lock(self.root),c)
    def test_15_no_overwrite_locked(self):
        self.locked()
        with self.assertRaises(CohortError):lock_cohort(self.root)
    def test_16_rejects_altered_checkpoint(self):
        draft_cohort(self.root)
        (self.root/'weights/epic100/tsm_rgb.ckpt').write_bytes(b'changed')
        with self.assertRaises(CohortError):lock_cohort(self.root)
    def test_17_rejects_altered_training_metadata(self):
        draft_cohort(self.root);self.annotation.write_text(self.annotation.read_text()+'P07_03_0,P07,P07_03,1,2\n')
        with self.assertRaises(CohortError):lock_cohort(self.root)
    def test_18_rejects_validation_video(self):
        draft=draft_cohort(self.root);draft['train'][0].update(video_id='P01_11',participant_id='P01')
        write_report(self.root/DRAFT_REL,draft)
        with self.assertRaises(CohortError):lock_cohort(self.root)
    def test_19_rejects_duplicate_participants(self):
        draft=draft_cohort(self.root);draft['development'][0].update(video_id='P02_02',participant_id='P02')
        write_report(self.root/DRAFT_REL,draft)
        with self.assertRaises(CohortError):lock_cohort(self.root)
    def test_20_preexisting_prediction_disallowed(self):
        draft_cohort(self.root);fp=self.root/OUT_REL/'P02_01_tsm_windows.json'
        write_report(fp,{'status':'not-valid'})
        with self.assertRaises(CohortError):lock_cohort(self.root)
    def test_21_lock_tamper_fingerprint(self):
        self.locked();p=self.root/LOCK_REL;lock=read_json(p)
        lock['train'][0]['video_id']='P02_02';write_report(p,lock)
        with self.assertRaises(CohortError):load_lock(self.root)
    def test_22_lock_tamper_checkpoint(self):
        self.locked();(self.root/'weights/epic100/tsm_rgb.ckpt').write_bytes(b'altered')
        with self.assertRaises(CohortError):load_lock(self.root)
    def test_23_locked_never_reads_validation_gt(self):
        self.locked();self.assertTrue((self.root/LOCK_REL).is_file())
        self.assertNotIn('narration_id',json.dumps(load_lock(self.root)))
    def test_24_requires_exact_3_plus_2(self):
        d=draft_cohort(self.root);d['train']=d['train'][:2];write_report(self.root/DRAFT_REL,d)
        with self.assertRaises(CohortError):lock_cohort(self.root)

class FreezeTests(CohortFixture):
    def test_25_empty_audit(self):
        self.locked();a=audit_cohort(self.root)
        self.assertEqual(len(a['missing_predictions']),5)
        self.assertEqual(a['status'],'AWAITING_BATCH_PREDICTIONS')
    def test_26_freeze_requires_five(self):
        self.locked()
        with self.assertRaises(CohortError):freeze_v150_protocol(self.root)
    def test_27_complete_five_frozen(self):
        self.locked();self.reports();a=audit_cohort(self.root)
        self.assertEqual(a['status'],'READY_TO_FREEZE_V150_PROTOCOL')
        protocol=freeze_v150_protocol(self.root)
        self.assertEqual(len(protocol['train']),3);self.assertEqual(len(protocol['development']),2)
    def test_28_freeze_idempotent(self):
        self.locked();self.reports()
        self.assertEqual(freeze_v150_protocol(self.root),freeze_v150_protocol(self.root))
    def test_29_rejects_wrong_report_checkpoint(self):
        self.locked();self.reports()
        p=self.root/OUT_REL/'P02_01_tsm_windows.json';r=read_json(p)
        r['model']['checkpoint_sha256']='a'*64;write_report(p,r)
        a=audit_cohort(self.root)
        self.assertEqual(a['status'],'BLOCKED_PREDICTION_INTEGRITY')
    def test_30_rejects_wrong_model_class(self):
        self.locked();self.reports()
        p=self.root/OUT_REL/'P02_01_tsm_windows.json';r=read_json(p)
        r['model']['model_name']='GENERIC_KINETICS';write_report(p,r)
        self.assertEqual(len(audit_cohort(self.root)['rejected_predictions']),1)
    def test_31_rejects_partial_report(self):
        self.locked();self.reports()
        p=self.root/OUT_REL/'P02_01_tsm_windows.json';r=read_json(p)
        r['model']['full_video_processed']=False;write_report(p,r)
        self.assertEqual(audit_cohort(self.root)['status'],'BLOCKED_PREDICTION_INTEGRITY')
    def test_32_rejects_modified_existing_protocol(self):
        self.locked();self.reports()
        write_report(self.root/PROTOCOL_REL,{'protocol':'different'})
        with self.assertRaises(CohortError):freeze_v150_protocol(self.root)
    def test_33_prediction_hash_frozen(self):
        self.locked();self.reports();p=freeze_v150_protocol(self.root)
        self.assertEqual(len(p['train'][0]['prediction_sha256']),64)
    def test_34_freeze_does_not_change_v080_outputs(self):
        self.locked();self.reports()
        p=self.root/OUT_REL/'P03_01_tsm_windows.json';before=p.read_bytes()
        freeze_v150_protocol(self.root)
        self.assertEqual(before,p.read_bytes())

class ProvenanceTests(CohortFixture):
    def test_47_pinned_source_commit(self):
        self.locked();self.reports()
        p=self.root/OUT_REL/'P02_01_tsm_windows.json';data=read_json(p)
        data['model']['source']['commit']='0'*40
        write_report(p,data)
        self.assertEqual(audit_cohort(self.root)['status'],'BLOCKED_PREDICTION_INTEGRITY')
    def test_48_nonofficial_source(self):
        self.locked();self.reports()
        p=self.root/OUT_REL/'P02_01_tsm_windows.json';data=read_json(p)
        data['model']['source']['remote']='https://example.com/repo.git'
        write_report(p,data)
        self.assertEqual(audit_cohort(self.root)['status'],'BLOCKED_PREDICTION_INTEGRITY')
    def test_49_preprocessing_drift(self):
        self.locked();self.reports()
        p=self.root/OUT_REL/'P02_01_tsm_windows.json';data=read_json(p)
        data['model']['preprocessing']['std']=[.229,.224,.225]
        write_report(p,data)
        self.assertEqual(audit_cohort(self.root)['status'],'BLOCKED_PREDICTION_INTEGRITY')
    def test_50_prefers_existing_participant(self):
        self.video('P07_02')
        plan=draft_cohort(self.root)
        self.assertEqual(plan['train'][0]['participant_id'],'P07')
    def test_51_model_stride_drift(self):
        self.locked();self.reports()
        p=self.root/OUT_REL/'P02_01_tsm_windows.json';data=read_json(p)
        data['model']['stride_seconds']=1.
        write_report(p,data)
        self.assertEqual(audit_cohort(self.root)['status'],'BLOCKED_PREDICTION_INTEGRITY')

class CLITests(CohortFixture):
    def test_35_without_lock_no_download_plan(self):
        with self.assertRaises(FileNotFoundError):runner.plan_download(self.root)
    def test_36_dry_run_no_download(self):
        self.locked()
        with patch.object(runner.subprocess,'run',side_effect=AssertionError('network access')):
            p=runner.plan_download(self.root)
        self.assertFalse(p['large_media_download_started'])
        self.assertEqual(p['selected_video_ids'],['P02_01'])
    def test_37_plan_limits_downloads_to_one(self):
        self.locked();self.assertEqual(len(runner.plan_download(self.root)['selected_video_ids']),1)
        with self.assertRaises(CohortError):runner.plan_download(self.root,maximum=5)
    def test_38_media_present(self):
        self.locked()
        for i in range(2,7):self.video(f'P{i:02d}_01')
        self.assertEqual(runner.plan_download(self.root)['status'],'ALL_COHORT_MEDIA_PRESENT')
    def test_39_infer_no_video_safe(self):
        self.locked();self.assertEqual(runner.infer_one(self.root)['status'],'NO_PENDING_LOCAL_VIDEO')
    def test_40_infer_one_mock(self):
        self.locked();self.video('P02_01')
        def fake_inference(_,__,___,**options):
            vid='P02_01';r=sample(vid)
            r['model']['checkpoint_sha256']=load_lock(self.root)['checkpoint_sha256']
            r['model']['model_name']='OFFICIAL_EPIC100_TSM_RGB_STRICT_WEIGHTS_ONLY'
            r['model']['source']={'remote':'https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM.git',
                                  'commit':'e8e1a791944305c33adef09a966c51c0dfef0d38'}
            r['model']['preprocessing']={'frames':8,'center_crop':224,'short_side':256,
                  'mean':[.485,.456,.406],'std':[.485,.456,.406]}
            path=self.root/OUT_REL/(vid+'_tsm_windows.json');write_report(path,r)
            return {'windows_path':str(path)}
        with patch.object(runner,'audit_cohort',wraps=audit_cohort) as audit:
            with patch('run_epic_tsm_v080.inference',side_effect=fake_inference):
                output=runner.infer_one(self.root)
        self.assertEqual(output['status'],'ONE_TRAIN_SPLIT_VIDEO_INFERRED')
        self.assertEqual(output['complete'],1)
    def test_41_no_overwrite_bad_predictions(self):
        self.locked();self.video('P02_01')
        write_report(self.root/OUT_REL/'P02_01_tsm_windows.json',{'bad':True})
        with self.assertRaises(CohortError):runner.infer_one(self.root)
    def test_42_no_unauthorized_cli_lock(self):
        draft_cohort(self.root)
        with patch.object(runner,'ROOT',self.root):
            with patch.object(sys,'argv',['x','--mode','lock','--root',str(self.root)]):
                self.assertEqual(runner.main(),2)
        self.assertFalse((self.root/LOCK_REL).exists())
    def test_43_no_unauthorized_cli_download(self):
        self.locked()
        with patch.object(sys,'argv',['x','--mode','download','--root',str(self.root)]):
            self.assertEqual(runner.main(),2)
    def test_44_no_unauthorized_cli_inference(self):
        self.locked()
        with patch.object(sys,'argv',['x','--mode','infer-one','--root',str(self.root)]):
            self.assertEqual(runner.main(),2)
    def test_45_audit_cli_no_gpu(self):
        self.locked()
        with patch.object(sys,'argv',['x','--mode','audit','--root',str(self.root)]):
            self.assertEqual(runner.main(),0)
        self.assertTrue((self.root/'reports/v160/training_data_status.json').exists())
    def test_46_catalog_cli_no_gpu(self):
        with patch.object(sys,'argv',['x','--mode','catalog','--root',str(self.root)]):
            self.assertEqual(runner.main(),0)

if __name__=='__main__':unittest.main()
