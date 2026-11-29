from pathlib import Path
import csv
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from download_epic_pilot import plan_download

class TestDownloadPlan(unittest.TestCase):
    def make_manifest(self,root):
        f=root/'datasets/manifests/epic_validation_pilot.csv'
        f.parent.mkdir(parents=True)
        with f.open('w',newline='',encoding='utf-8') as h:
            w=csv.DictWriter(h,fieldnames=['video_id'])
            w.writeheader()
            w.writerows([{'video_id':'P01_01'},{'video_id':'P02_02'}])
    def test_defaults_only_one_video_and_blocked_missing_csv(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.make_manifest(root)
            p=plan_download(root)
            self.assertEqual(p['ids'],['P01_01'])
            self.assertEqual(len(p['missing_metadata']),3)
            self.assertFalse(p['downloader'].exists())
    def test_max_two(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.make_manifest(root)
            self.assertEqual(plan_download(root,max_videos=2)['ids'],['P01_01','P02_02'])
    def test_bad_count(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.make_manifest(root)
            with self.assertRaises(ValueError):plan_download(root,max_videos=0)
    def test_invalid_ids_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.make_manifest(root)
            p=root/'datasets/manifests/epic_validation_pilot.csv'
            p.write_text('video_id\n../../escape\n',encoding='utf-8')
            with self.assertRaises(ValueError):plan_download(root)
