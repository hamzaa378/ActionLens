import sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import spatial_recognition_v340 as s
from actionlens.training_cohort_v160 import CohortError, canonical_sha, file_digest
from actionlens.epic_actions import Action

class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.p=[1/97]*97+[1/300]*300
        self.v={k:[self.p[:],self.p[:],self.p[:]] for k in s.VIEWS}
    def test_landscape_center(self):self.assertEqual(s.crop_boxes(455,256)['center'],(115,16,339,240))
    def test_portrait(self):
        b=s.crop_boxes(256,455);self.assertEqual(b['side_a'],(16,0,240,224));self.assertEqual(b['side_b'],(16,231,240,455))
    def test_invalid_crop(self):
        with self.assertRaises(CohortError):s.crop_boxes(200,256)
    def test_crop_pixels_and_padding(self):
        import numpy as np
        raw=np.random.default_rng(1).integers(0,256,(2,256,455,3),dtype=np.uint8)
        views=s.crop_views(raw)
        self.assertEqual(set(views),set(s.VIEWS));self.assertTrue(all(x.shape==(8,3,224,224) for x in views.values()))
        np.testing.assert_array_equal(views['center'][0],raw[0,16:240,115:339,:].transpose(2,0,1))
        np.testing.assert_array_equal(views['center'][7],views['center'][1]);self.assertFalse(np.array_equal(views['side_a'],views['side_b']))
    def test_bad_frame_array(self):
        import numpy as np
        with self.assertRaises(CohortError):s.crop_views(np.zeros((0,256,455,3),dtype=np.uint8))
    def test_missing_view(self):
        with self.assertRaises(CohortError):s.validate_views({'center':self.v['center']})
    def test_bad_prob(self):
        self.v['zoom'][0][0]=2
        with self.assertRaises(ValueError):s.validate_views(self.v)
    def test_identity_fusion(self):
        result=s.top_policies(self.v);self.assertEqual(set(result),set(s.POLICIES))
        self.assertTrue(all(x==result['center_4s'] for x in result.values()))
    def test_noun_spatial_preserves_verb(self):
        def p(v,n):
            x=[0.]*397;x[v]=1.;x[97+n]=1.;return x
        self.v={'center':[p(2,3)]*3,**{k:[p(5,9)]*3 for k in s.VIEWS[1:]}}
        r=s.top_policies(self.v);self.assertEqual(r['noun_spatial_long70'][0]['verb_class'],2);self.assertEqual(r['noun_spatial_long70'][0]['noun_class'],9)
        self.assertEqual(r['multiscale_long70'][0]['verb_class'],5)
    def receipt(self):
        records=[{'interval':[0,4],'views':self.v}];return {'identity':{'x':1},'records':records,'records_sha256':canonical_sha(records),'elapsed_seconds':1.}
    def test_receipt(self):
        r=self.receipt();self.assertEqual(s.validate(r,{'x':1},[[0,4]],[{'probabilities':self.v['center']}],[0]),r['records'])
    def test_receipt_tamper(self):
        r=self.receipt();r['records_sha256']='bad'
        with self.assertRaises(CohortError):s.validate(r,{'x':1},[[0,4]],[],[0])
    def test_replay_mismatch(self):
        r=self.receipt();q=self.p[:];q[1]+=.005;q[0]-=.005
        with self.assertRaises(CohortError):s.validate(r,{'x':1},[[0,4]],[{'probabilities':[q]*3}],[0])
    def test_partial(self):
        r=self.receipt();wanted=[[0,4],[1,5]];old=[{'probabilities':self.v['center']}]*2
        self.assertEqual(len(s.validate(r,{'x':1},wanted,old,[0,1],True)),1)
        with self.assertRaises(CohortError):s.validate(r,{'x':1},wanted,old,[0,1])
    def test_invalid_mode(self):
        with self.assertRaises(CohortError):s.run(Path('.'),'delete')
    def test_metrics(self):
        from types import SimpleNamespace
        gt=[SimpleNamespace(video_id='P22_103',start=0.,end=4.,verb_class=0,noun_class=0)]
        m=s.metrics(self.receipt()['records'],'P22_103',gt)
        self.assertEqual(m['center_4s']['correct'],1);self.assertEqual(m['panorama_4s']['net_correct'],0)
        a=s.aggregate({'P22_103':{'metrics':m}});self.assertEqual(a['center_4s']['eligible'],1)
    def test_development_gt_rejected(self):
        from types import SimpleNamespace
        with self.assertRaises(CohortError):s.metrics(self.receipt()['records'],'P22_103',[SimpleNamespace(video_id='P05_01')])
    def test_pair_comparison(self):
        from types import SimpleNamespace
        g=[SimpleNamespace(start=0.,end=4.,verb_class=2,noun_class=3)]
        a={'window_start':0,'window_end':4,'verb_class':2,'noun_class':3};b=dict(a,noun_class=4)
        self.assertEqual(s.compare([a],[b],g),{'corrected':1,'introduced':0,'net_correct':1})
