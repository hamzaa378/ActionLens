from pathlib import Path
import csv
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from actionlens.foundation import parse_hhmmss, valid_video_id, read_epic_annotations, select_epic_pilot, find_epic_video
from build_epic_manifest import build
from audit_datasets import audit

class FoundationTests(unittest.TestCase):
    def test_time_valid(self):
        self.assertAlmostEqual(parse_hhmmss('00:01:02.50'),62.5)
    def test_time_invalid(self):
        for s in ('1','00:61:00.0','-1:00:00','foo'):
            with self.subTest(s=s),self.assertRaises(ValueError): parse_hhmmss(s)
    def test_video_ids(self):
        self.assertTrue(valid_video_id('P01_01'))
        self.assertTrue(valid_video_id('P30_103'))
        self.assertFalse(valid_video_id('../../escape'))
        self.assertFalse(valid_video_id('P01/01'))
    def _make_csv(self,root):
        path=root/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv'
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=['video_id','start_timestamp','stop_timestamp','verb','noun'])
            writer.writeheader()
            writer.writerows([
              {'video_id':'P02_02','start_timestamp':'00:00:01.0','stop_timestamp':'00:00:05.0','verb':'open','noun':'drawer'},
              {'video_id':'P01_01','start_timestamp':'00:00:02.0','stop_timestamp':'00:00:03.0','verb':'take','noun':'cup'},
              {'video_id':'P01_01','start_timestamp':'00:00:04.0','stop_timestamp':'00:00:06.0','verb':'put','noun':'cup'},
              {'video_id':'MALFORMED','start_timestamp':'00:00:04.0','stop_timestamp':'00:00:06.0','verb':'put','noun':'cup'}])
        return path
    def test_annotation_and_select(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            records=read_epic_annotations(self._make_csv(root))
            self.assertEqual(set(records),{'P01_01','P02_02'})
            self.assertEqual(records['P01_01']['action_count'],2)
            self.assertEqual(records['P01_01']['annotated_end_s'],6)
            self.assertEqual(select_epic_pilot(records,1)[0]['video_id'],'P01_01')
    def test_missing_annotation(self):
        with self.assertRaises(FileNotFoundError):read_epic_annotations(Path('never-a-real-file.csv'))
    def test_missing_headers(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'bad.csv';p.write_text('wrong,other\na,b\n',encoding='utf-8')
            with self.assertRaises(ValueError):read_epic_annotations(p)
    def test_bad_pilot_limit(self):
        with self.assertRaises(ValueError):select_epic_pilot({},0)
    def test_media_discovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.assertIsNone(find_epic_video(root,'P01_01'))
            f=root/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P01/videos/P01_01.MP4'
            f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b'not a real video')
            self.assertEqual(find_epic_video(root,'P01_01'),f)
    def test_manifest_generation_and_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self._make_csv(root)
            csv_path=build(root,2)
            with csv_path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertTrue(all(row['video_status']=='NOT_DOWNLOADED' for row in rows))
            self.assertEqual(audit(root,strict=False),0)
            self.assertEqual(audit(root,strict=True),2)
            data=__import__('json').loads((root/'reports/dataset_audit.json').read_text(encoding='utf-8'))
            self.assertEqual(data['overall_status'],'METADATA_INCOMPLETE')
            self.assertFalse(data['media_downloaded_by_this_audit'])

if __name__=='__main__':unittest.main()
