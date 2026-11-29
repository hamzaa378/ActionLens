import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_tsm_v080 import (
    OFFICIAL_MEAN,OFFICIAL_STD,FRAMES,VERBS,NOUNS,CLASSES,
    TSMCompatibilityError,center_crop_shape,exact_prefix_mapping,
    normalize_rgb_frames,rank_pair_logits,safe_checkpoint,summarize_state,
    survey_checkpoint,sha256_file,write_json_atomic,load_tsm_progress,save_tsm_progress
)
mod_spec=importlib.util.spec_from_file_location('run_epic_tsm_v080',ROOT/'scripts/run_epic_tsm_v080.py')
mod=importlib.util.module_from_spec(mod_spec)
mod_spec.loader.exec_module(mod)

class TSMAdapterTests(unittest.TestCase):
    def test_official_preprocessing_constants(self):
        self.assertEqual(OFFICIAL_STD,OFFICIAL_MEAN)
        self.assertEqual((FRAMES,VERBS,NOUNS,CLASSES),(8,97,300,397))
    def test_resize_16_9(self):self.assertEqual(center_crop_shape(1920,1080),(455,256))
    def test_resize_vertical(self):self.assertEqual(center_crop_shape(1080,1920),(256,455))
    def test_resize_square(self):self.assertEqual(center_crop_shape(512,512),(256,256))
    def test_resize_invalid(self):
        with self.assertRaises(ValueError):center_crop_shape(0,300)
    def test_empty_state_rejected(self):
        with self.assertRaises(TSMCompatibilityError):summarize_state({})
    def test_tensor_survey_head_shape(self):
        class Dummy:
            shape=(397,2048)
        r=summarize_state({'model.new_fc.weight':Dummy()})
        self.assertEqual(len(r['candidate_classifier_heads']),1)
    def test_exact_mapping_strips_prefix(self):
        class Dummy:
            shape=(4,3)
        p,v=exact_prefix_mapping({'network.layer':Dummy()},{'layer':Dummy()})
        self.assertEqual(p,'network.')
        self.assertEqual(set(v),{'layer'})
    def test_mapping_refuses_partial(self):
        class Dummy:
            shape=(1,)
        with self.assertRaises(TSMCompatibilityError):
            exact_prefix_mapping({'m.a':Dummy()},{'a':Dummy(),'b':Dummy()})
    def test_mapping_refuses_shape_mismatch(self):
        class Dummy:
            def __init__(self,shape):self.shape=shape
        with self.assertRaises(TSMCompatibilityError):
            exact_prefix_mapping({'m.a':Dummy((3,))},{'a':Dummy((4,))})
    def test_segments_merge(self):
        rows=[{'video_id':'P01_11','window_start':0,'window_end':4,'verb_class':4,'noun_class':5,'confidence':.7},
              {'video_id':'P01_11','window_start':2,'window_end':6,'verb_class':4,'noun_class':5,'confidence':.8},
              {'video_id':'P01_11','window_start':4,'window_end':8,'verb_class':4,'noun_class':8,'confidence':.6}]
        events=mod.segments_from_windows(rows,duration=10,stride=2)
        self.assertEqual(len(events),2)
        self.assertEqual(events[0]['start'],1)
        self.assertEqual(events[0]['end'],5)
        self.assertEqual(events[0]['confidence'],.8)
    def test_segments_no_gt(self):
        self.assertEqual(mod.segments_from_windows([],duration=10,stride=2),[])
    def test_segments_bad_threshold(self):
        with self.assertRaises(ValueError):mod.segments_from_windows([],duration=10,stride=2,min_conf=2)
    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'new'/'a.json'
            write_json_atomic(p,{'x':4})
            self.assertEqual(json.loads(p.read_text())['x'],4)
            self.assertFalse(p.with_name('a.json.tmp').exists())
    def test_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'missing.ckpt'
            with self.assertRaises(TSMCompatibilityError):safe_checkpoint(p)
            r=survey_checkpoint(p,Path(td)/'r.json')
            self.assertEqual(r['status'],'CHECKPOINT_NOT_FOUND')
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch optional')
    def test_weights_only_checkpoint(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'good.ckpt'
            torch.save({'state_dict':{'model.new_fc.weight':torch.ones((397,2048))}},p)
            self.assertEqual(tuple(safe_checkpoint(p)['model.new_fc.weight'].shape),(397,2048))
            data=survey_checkpoint(p,Path(td)/'survey.json')
            self.assertEqual(data['status'],'SAFE_TENSORS_INSPECTED_NOT_MODEL_INFERENCE')
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch optional')
    def test_logit_pair(self):
        import torch
        logits=torch.full((397,),-100.)
        logits[4]=10
        logits[97+8]=12
        top=rank_pair_logits(logits,torch)
        self.assertEqual((top[0]['verb_class'],top[0]['noun_class']),(4,8))
        self.assertGreater(top[0]['confidence'],.99)
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch optional')
    def test_logits_wrong_count(self):
        import torch
        with self.assertRaises(TSMCompatibilityError):rank_pair_logits(torch.zeros(400),torch)
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch optional')
    def test_logits_nan(self):
        import torch
        x=torch.zeros(397);x[0]=float('nan')
        with self.assertRaises(TSMCompatibilityError):rank_pair_logits(x,torch)
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch optional')
    def test_correct_mean_std(self):
        import torch
        x=torch.full((8,3,224,224),255,dtype=torch.uint8)
        y=normalize_rgb_frames(x,torch)
        self.assertEqual(tuple(y.shape),(1,24,224,224))
        self.assertAlmostEqual(float(y[0,0,0,0]),(1-.485)/.485,places=5)
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch optional')
    def test_wrong_frame_count(self):
        import torch
        with self.assertRaises(TSMCompatibilityError):
            normalize_rgb_frames(torch.zeros(7,3,224,224),torch)
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch optional')
    def test_safe_checkpoint_rejects_non_tensors(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'bad.ckpt'
            torch.save({'state_dict':{'x':123}},p)
            with self.assertRaises(TSMCompatibilityError):safe_checkpoint(p)

class TSMResumeTests(unittest.TestCase):
    def test_valid_resume(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'partial.json'
            ident={'checkpoint':'a'*64,'model':'TSM'}
            windows=[(0.,4.),(2.,6.)]
            rows=[{'window_index':0,'window_start':0.,'window_end':4.,
                   'verb_class':2,'noun_class':3,'confidence':.4}]
            save_tsm_progress(p,ident,rows)
            self.assertEqual(load_tsm_progress(p,ident,windows),rows)
    def test_reject_identity_change(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'partial.json'
            save_tsm_progress(p,{'model':'a'},[])
            with self.assertRaises(TSMCompatibilityError):load_tsm_progress(p,{'model':'b'},[(0.,4.)])
    def test_reject_bad_confidence(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'partial.json'
            save_tsm_progress(p,{},[{'window_index':0,'window_start':0.,'window_end':4.,
                                      'verb_class':2,'noun_class':3,'confidence':10}])
            with self.assertRaises(TSMCompatibilityError):load_tsm_progress(p,{},[(0.,4.)])

if __name__=='__main__':unittest.main()
