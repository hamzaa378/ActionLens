"""v0.18 unit tests: strict source, train-only labels, deterministic planning and non-overwrite."""
from __future__ import annotations
import json
from pathlib import Path, PureWindowsPath
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tests'))
from test_v150_train_reranker import sample
from actionlens.training_cohort_v160 import (
    ANNOTATION_REL, OUT_REL, PROTOCOL_REL, CHECKPOINT_REL,
    file_digest,write_report,read_json,EXPECTED_PREPROCESS,PINNED_MODEL_COMMIT)
from actionlens.model_improvement_v180 import (
    ImprovementError,frozen_protocol,training_evidence,window_diagnosis,
    select_clips,training_plan,verify_frozen_plan,head_linear_modules,
    freeze_backbone,digest_dict,candidate_path,evidence_path,write_once_json,
    native_head_train,native_head_development)
from actionlens.epic_actions import Action

class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        ck=self.root/CHECKPOINT_REL;ck.parent.mkdir(parents=True)
        ck.write_bytes(b'fixture-checkpoint-is-not-a-real-neural-network')
        self.ck=file_digest(ck)
        ann=self.root/ANNOTATION_REL;ann.parent.mkdir(parents=True)
        lines=['video_id,participant_id,narration_id,start_timestamp,stop_timestamp,verb,noun,verb_class,noun_class']
        self.train=[];self.dev=[]
        for group,ids in ((self.train,(2,3,4)),(self.dev,(5,6))):
            for number in ids:
                vid=f'P{number:02d}_01';pid=vid[:3]
                lines.append(f'{vid},{pid},{vid}_1,00:00:00.000,00:00:10.000,take,plate,0,0')
                lines.append(f'{vid},{pid},{vid}_2,00:00:10.000,00:00:20.000,take,plate,0,0')
                video=self.root/f'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/{pid}/videos/{vid}.MP4'
                video.parent.mkdir(parents=True);video.write_bytes(('fixture_'+vid).encode())
                obj=sample(vid)
                obj['model']['checkpoint_sha256']=self.ck
                obj['model']['source']={'remote':'https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM.git',
                    'commit':PINNED_MODEL_COMMIT}
                obj['model']['preprocessing']=EXPECTED_PREPROCESS
                obj['model']['full_video_processed']=True
                output=self.root/OUT_REL/(vid+'_tsm_windows.json')
                write_report(output,obj)
                group.append({'participant_id':pid,'video_id':vid,'prediction_sha256':file_digest(output)})
        ann.write_text('\n'.join(lines)+'\n',encoding='utf8')
        p={'protocol':'ACTIONLENS_V150_TRAIN_ONLY_TOP5_RERANKER',
           'annotations':'EPIC_100_train.csv','checkpoint_sha256':self.ck,
           'frozen_before_annotations':True,'automatic_promotion':False,
           'train':self.train,'development':self.dev}
        write_report(self.root/PROTOCOL_REL,p)
        self.protocol=p

    def evidence(self):return training_evidence(self.root)
    def plan(self):
        p,d=self.evidence();return training_plan(self.root,p,d)

class ProtocolGuardTests(Fixture):
    def test_01_protocol_verified(self):self.assertEqual(len(frozen_protocol(self.root)['train']),3)
    def test_02_no_protocol(self):
        (self.root/PROTOCOL_REL).unlink()
        with self.assertRaises(ImprovementError):frozen_protocol(self.root)
    def test_03_modified_base_checkpoint(self):
        (self.root/CHECKPOINT_REL).write_bytes(b'changed')
        with self.assertRaises(ImprovementError):frozen_protocol(self.root)
    def test_04_wrong_train_participants(self):
        p=read_json(self.root/PROTOCOL_REL);p['train'][0]['participant_id']='P07';p['train'][0]['video_id']='P07_01'
        write_report(self.root/PROTOCOL_REL,p)
        with self.assertRaises(ValueError):frozen_protocol(self.root)
    def test_05_p01_train_forbidden(self):
        p=read_json(self.root/PROTOCOL_REL);p['train'][0]['participant_id']='P01';p['train'][0]['video_id']='P01_11'
        write_report(self.root/PROTOCOL_REL,p)
        with self.assertRaises(ValueError):frozen_protocol(self.root)
    def test_06_overlap_dev_forbidden(self):
        p=read_json(self.root/PROTOCOL_REL);p['development'][0]['participant_id']='P02';p['development'][0]['video_id']='P02_02'
        write_report(self.root/PROTOCOL_REL,p)
        with self.assertRaises(ValueError):frozen_protocol(self.root)
    def test_07_modified_prediction_detected(self):
        path=self.root/OUT_REL/'P02_01_tsm_windows.json';path.write_text('{}')
        with self.assertRaises(ImprovementError):self.evidence()
    def test_08_missing_prediction_detected(self):
        (self.root/OUT_REL/'P03_01_tsm_windows.json').unlink()
        with self.assertRaises(ImprovementError):self.evidence()
    def test_09_wrong_preprocessing_detected(self):
        path=self.root/OUT_REL/'P04_01_tsm_windows.json';v=read_json(path)
        v['model']['preprocessing']['std']=[.229,.224,.225]
        write_report(path,v)
        p=read_json(self.root/PROTOCOL_REL)
        p['train'][2]['prediction_sha256']=file_digest(path)
        write_report(self.root/PROTOCOL_REL,p)
        with self.assertRaises(ImprovementError):self.evidence()
    def test_10_wrong_commit_detected(self):
        path=self.root/OUT_REL/'P04_01_tsm_windows.json';v=read_json(path)
        v['model']['source']['commit']='0'*40;write_report(path,v)
        p=read_json(self.root/PROTOCOL_REL);p['train'][2]['prediction_sha256']=file_digest(path)
        write_report(self.root/PROTOCOL_REL,p)
        with self.assertRaises(ImprovementError):self.evidence()
    def test_11_missing_annotation(self):
        (self.root/ANNOTATION_REL).unlink()
        with self.assertRaises(ImprovementError):self.evidence()
    def test_12_dev_never_loaded_for_training(self):
        _,d=self.evidence();self.assertEqual(sorted(d),['P02_01','P03_01','P04_01'])
        self.assertEqual(set(d)&{'P05_01','P06_01'},set())

class AtlasTests(Fixture):
    def test_13_eligible_accounting(self):
        _,d=self.evidence();r=window_diagnosis(d)
        self.assertEqual(r['train_eligible_windows'],30)
        self.assertEqual(r['train_correct_windows'],30)
        self.assertEqual(sum(x['eligible'] for x in r['confidence_bins']),30)
    def test_14_deterministic(self):
        _,d=self.evidence();self.assertEqual(window_diagnosis(d),window_diagnosis(d))
    def test_15_no_dev_in_atlas(self):
        _,d=self.evidence();r=window_diagnosis(d)
        self.assertFalse(r['development_annotations_accessed'])
    def test_16_refuse_dev_report_in_diagnosis(self):
        _,d=self.evidence();d['P05_01']=d.pop('P02_01')
        with self.assertRaises(ImprovementError):window_diagnosis(d)
    def test_17_correct_top5_absent(self):
        _,d=self.evidence()
        obj,gt=d['P02_01'];d['P02_01']=(obj,[Action('P02_01','n1',0.,20.,'new','new',81,91)])
        r=window_diagnosis(d)
        self.assertEqual(r['train_outside_top5'],10)
    def test_18_wrong_noun_report(self):
        _,d=self.evidence();obj,gt=d['P02_01']
        for row in obj['raw_windows']:
            row['noun_class']=1
            row['top5'][0]['noun_class']=1
        r=window_diagnosis(d)
        self.assertEqual(r['train_wrong_noun_only'],10)
    def test_19_wrong_verb_report(self):
        _,d=self.evidence();obj,gt=d['P02_01']
        for row in obj['raw_windows']:
            row['verb_class']=1
            row['top5'][0]['verb_class']=1
        r=window_diagnosis(d)
        self.assertEqual(r['train_wrong_verb_only'],10)
    def test_20_both_wrong_report(self):
        _,d=self.evidence();obj,gt=d['P02_01']
        for row in obj['raw_windows']:
            row['verb_class']=5;row['noun_class']=5
            row['top5'][0]['verb_class']=5;row['top5'][0]['noun_class']=5
        r=window_diagnosis(d)
        self.assertEqual(r['train_both_wrong'],10)
    def test_21_empty_gt_rejected(self):
        _,d=self.evidence()
        d['P02_01']=(d['P02_01'][0],[])
        self.assertEqual(window_diagnosis(d)['train_eligible_windows'],20)
        for vid in d:d[vid]=(d[vid][0],[])
        with self.assertRaises(ImprovementError):window_diagnosis(d)

class SamplingTests(Fixture):
    def _actions(self,n):return [Action('P02_01',str(i),i*2.,i*2.+1.,'take','plate',0,0) for i in range(n)]
    def test_22_fewer_than_limit(self):self.assertEqual(len(select_clips(self._actions(5),max_clips=10)),5)
    def test_23_fixed_quantile_sampling(self):
        selected=select_clips(self._actions(25),max_clips=5)
        self.assertEqual([x['start'] for x in selected],[0.,12.,24.,36.,48.])
    def test_24_single_clip(self):self.assertEqual(select_clips(self._actions(5),max_clips=1)[0]['start'],4.)
    def test_25_invalid_clip_count(self):
        for bad in (0,65,-1,1.5):
            with self.assertRaises(ImprovementError):select_clips(self._actions(4),bad)
    def test_26_invalid_duration_excluded(self):
        x=[Action('P02_01','bad',0.,13.,'take','plate',0,0),Action('P02_01','ok',20.,22.,'take','plate',0,0)]
        self.assertEqual(select_clips(x)[0]['narration_id'],'ok')
    def test_27_no_clips(self):
        with self.assertRaises(ImprovementError):select_clips([])
    def test_28_plan_stable(self):self.assertEqual(self.plan(),self.plan())
    def test_29_frozen_plan_valid(self):
        p=self.plan();self.assertEqual(verify_frozen_plan(self.root,p),p)
    def test_30_changed_media_rejected(self):
        p=self.plan()
        path=self.root/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P02/videos/P02_01.MP4'
        path.write_bytes(b'alt')
        with self.assertRaises(ImprovementError):verify_frozen_plan(self.root,p)
    def test_31_changed_plan_params_rejected(self):
        p=self.plan();p['epochs']=50
        with self.assertRaises(ImprovementError):verify_frozen_plan(self.root,p)
    def test_32_never_auto_promote(self):
        p=self.plan();self.assertIs(p['automatic_model_promotion'],False)
        self.assertFalse(p['development_labels_allowed_for_fitting'])
    def test_33_candidate_paths_not_base_checkpoint(self):
        p=self.plan()
        candidate=candidate_path(self.root,p)
        self.assertNotEqual(candidate,self.root/CHECKPOINT_REL)
        # Compare path components, not platform-dependent '/' or '\\' strings.
        self.assertEqual(candidate.relative_to(self.root).parts[:2],('weights','actionlens_v180'))
        self.assertEqual(candidate.suffix,'.pt')
    def test_33b_windows_and_posix_candidate_components(self):
        # Reproduce the separator case even when this suite runs on Linux.
        p=self.plan()
        relative=candidate_path(self.root,p).relative_to(self.root)
        windows_relative=PureWindowsPath(*relative.parts)
        self.assertEqual(windows_relative.parts,relative.parts)
        self.assertEqual(windows_relative.parts[:2],('weights','actionlens_v180'))
    def test_34_existing_report_not_overwritten(self):
        target=self.root/'reports/v180/test.json';write_once_json(target,{'a':1});write_once_json(target,{'a':1})
        with self.assertRaises(ImprovementError):write_once_json(target,{'a':2})
    def test_35_no_cuda_fit_requires_explicit(self):
        p=self.plan()
        with self.assertRaises(ImprovementError):native_head_train(self.root,p,device='cpu')
    def test_36_dev_requires_existing_fit(self):
        p=self.plan()
        with self.assertRaises(ImprovementError):native_head_development(self.root,p)

class HeadGuardTests(unittest.TestCase):
    def test_37_find_unique_head(self):
        class P:
            def __init__(self):self.grad=True
            def requires_grad_(self,x):self.grad=x
            def numel(self):return 397
            @property
            def requires_grad(self):return self.grad
        class Head:
            out_features=397
            def __init__(self):self.p=[P()]
            def parameters(self):return self.p
        class Other:out_features=97
        class FakeTorch:nn=type('NN',(),{'Linear':type('Linear',(),{})})
        # Build actual fake instances with matching isinstance type.
        h=FakeTorch.nn.Linear();h.out_features=397;h.parameters=lambda:[P()]
        class Model:
            def named_modules(self):return [('head',h)]
        self.assertEqual(head_linear_modules(Model(),FakeTorch)[0],'head')
    def test_38_reject_duplicate_head(self):
        class Torch:nn=type('NN',(),{'Linear':type('Linear',(),{})})
        a=Torch.nn.Linear();a.out_features=397
        class Net:
            def named_modules(self):return [('a',a),('b',a)]
        with self.assertRaises(ImprovementError):head_linear_modules(Net(),Torch)
    def test_39_reject_no_head(self):
        class Torch:nn=type('NN',(),{'Linear':type('Linear',(),{})})
        class Net:
            def named_modules(self):return []
        with self.assertRaises(ImprovementError):head_linear_modules(Net(),Torch)
    def test_40_unique_digest(self):
        self.assertNotEqual(digest_dict({'epochs':2}),digest_dict({'epochs':3}))

if __name__=='__main__':unittest.main()

class CLIIntegrationTests(Fixture):
    def _run(self,mode,authorize=None):
        import tsm_model_improvement_v180 as cli
        args=['tool','--mode',mode]
        if authorize:args+=['--authorize',authorize]
        with patch.object(cli,'ROOT',self.root),patch.object(sys,'argv',args):
            return cli.main()
    def test_41_atlas_plan_audit_end_to_end(self):
        self.assertEqual(self._run('atlas'),0)
        self.assertEqual(self._run('plan'),0)
        self.assertEqual(self._run('audit'),0)
        self.assertTrue((self.root/'reports/v180/recognition_error_dashboard.html').exists())
    def test_42_atlas_tamper_rejected(self):
        self._run('atlas');self._run('plan')
        path=self.root/'reports/v180/train_only_recognition_atlas.json'
        document=read_json(path);document['train_correct_windows']+=1
        write_report(path,document)
        self.assertEqual(self._run('audit'),2)
    def test_43_fit_requires_authorization(self):
        self.assertEqual(self._run('fit'),2)
    def test_44_dev_requires_authorization(self):
        self.assertEqual(self._run('dev'),2)

class TorchHeadSmokeTests(unittest.TestCase):
    def test_45_frozen_backbone_gradient_step_cpu(self):
        try:import torch
        except ImportError:self.skipTest('PyTorch not installed in CPU regression environment')
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone=torch.nn.Linear(5,8)
                self.classifier=torch.nn.Linear(8,397)
            def forward(self,x):return self.classifier(torch.relu(self.backbone(x)))
        torch.manual_seed(180);model=TinyModel()
        name,head=head_linear_modules(model,torch)
        self.assertEqual(name,'classifier')
        frozen_before=model.backbone.weight.detach().clone()
        head_before=head.weight.detach().clone()
        count=freeze_backbone(model,head)
        self.assertEqual(count,397*8+397)
        optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3)
        logits=model(torch.randn(1,5))
        loss=torch.nn.functional.cross_entropy(logits[:,:97],torch.tensor([1]))+torch.nn.functional.cross_entropy(logits[:,97:],torch.tensor([2]))
        loss.backward();optimizer.step()
        self.assertTrue(torch.equal(frozen_before,model.backbone.weight.detach()))
        self.assertFalse(torch.equal(head_before,head.weight.detach()))
    def test_46_weights_only_roundtrip_cpu(self):
        try:import torch
        except ImportError:self.skipTest('PyTorch unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'candidate.pt'
            torch.save({'head_state':{'weight':torch.ones(397,8),'bias':torch.zeros(397)},
                        'plan_sha256':'a'*64,'base_checkpoint_sha256':'b'*64},path)
            restored=torch.load(path,map_location='cpu',weights_only=True)
            self.assertEqual(tuple(restored['head_state']['weight'].shape),(397,8))
            self.assertEqual(restored['plan_sha256'],'a'*64)
