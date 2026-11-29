from __future__ import annotations
import csv,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from split_integrity_v070 import audit_splits

class SplitTests(unittest.TestCase):
    def write(self,folder,name,values):
        with (folder/name).open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=['video_id','narration_id']);w.writeheader()
            for v in values:w.writerow({'video_id':v,'narration_id':'foo'})
    def test_disjoint(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.write(root,'EPIC_100_train.csv',['P01_01','P01_02'])
            self.write(root,'EPIC_100_validation.csv',['P02_01'])
            r=audit_splits(root)
            self.assertEqual(r['status'],'DISJOINT');self.assertEqual(r['train_video_count'],2)
    def test_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.write(root,'EPIC_100_train.csv',['P01_01','P01_02'])
            self.write(root,'EPIC_100_validation.csv',['P01_01'])
            r=audit_splits(root)
            self.assertEqual(r['status'],'LEAKAGE_BLOCKED');self.assertEqual(r['overlap_count'],1)
    def test_header_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'EPIC_100_train.csv').write_text('wrong,header\na,b\n')
            self.write(root,'EPIC_100_validation.csv',['P01_01'])
            with self.assertRaises(ValueError):audit_splits(root)

if __name__=='__main__':unittest.main()
