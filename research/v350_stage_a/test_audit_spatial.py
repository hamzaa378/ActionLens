import copy
import json
import tempfile
import unittest
import subprocess
import sys
from pathlib import Path
from audit_spatial import analyze, validate, BASE

ROOT=Path(__file__).resolve().parent
FIXTURE=ROOT/'synthetic_v340_report.json'
class AuditTests(unittest.TestCase):
    def setUp(self):
        self.r=json.loads(FIXTURE.read_text(encoding='utf-8'))
    def test_reference(self):
        a=analyze(self.r)
        self.assertEqual((a['sampled_anchors'],a['eligible']),(320,200))
        self.assertEqual(a['skipped'],{'unannotated':100,'ambiguous_gt':20})
        self.assertEqual(a['policies'][0]['policy'],'panorama_4s')
        self.assertEqual(next(p['correct'] for p in a['policies'] if p['policy']==BASE),100)
        self.assertEqual([x['selected_correct'] for x in a['lopo_exploratory']],[110,110])
        self.assertEqual(len(a['duration_strata']),30)
        self.assertEqual(len(a['participant_comparison']),50)
    def test_wrong_plan(self):
        self.r['plan_sha256']='0'*64
        with self.assertRaises(ValueError): validate(self.r)
    def test_promotion(self):
        self.r['automatic_promotion']=True
        with self.assertRaises(ValueError): validate(self.r)
    def test_wrong_cohort(self):
        del self.r['per_video']['P21_01']
        with self.assertRaises(ValueError): validate(self.r)
    def test_replay(self):
        self.r['per_video']['P21_01']['center_replay']['top1_changes']=1
        with self.assertRaises(ValueError): validate(self.r)
    def test_bad_aggregate(self):
        self.r['aggregate'][BASE]['correct']+=1
        with self.assertRaises(ValueError): validate(self.r)
    def test_bad_strata(self):
        self.r['per_video']['P21_01']['metrics'][BASE]['duration_strata']['lt_2s']['correct']+=1
        with self.assertRaises(ValueError): validate(self.r)
    def test_corrections(self):
        self.r['per_video']['P21_01']['metrics']['panorama_4s']['net_correct']+=1
        with self.assertRaises(ValueError): validate(self.r)
    def test_cli_no_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/'report'
            cmd=[sys.executable,str(ROOT/'audit_spatial.py'),'--input',str(FIXTURE),'--output',str(out)]
            first=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(first.returncode,0,first.stderr)
            self.assertEqual(len(list(out.iterdir())),6)
            before=(out/'diagnostic.json').read_bytes()
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            self.assertEqual((out/'diagnostic.json').read_bytes(),before)
if __name__=='__main__': unittest.main()
