"""Regression coverage for the v0.2.0 acquisition and video-inventory foundation."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from actionlens.video_probe import summarize_ffprobe, probe_video
from probe_local_videos import inventory
from auto_prepare_datasets import run_pipeline, PIPELINE


class TestVideoProbe(unittest.TestCase):
    def test_audio_and_fractional_fps(self):
        data = {'format': {'duration': '20.250'}, 'streams': [
            {'codec_type': 'video', 'codec_name': 'h264', 'width': 1920, 'height': 1080, 'avg_frame_rate': '30000/1001'},
            {'codec_type': 'audio', 'codec_name': 'aac'}]}
        item = summarize_ffprobe(data)
        self.assertEqual(item['duration_seconds'], 20.25)
        self.assertAlmostEqual(item['avg_fps'], 29.97, places=2)
        self.assertTrue(item['has_audio'])
    def test_no_video_rejected(self):
        with self.assertRaises(ValueError):
            summarize_ffprobe({'format': {'duration': '10'}, 'streams': [{'codec_type': 'audio'}]})
    def test_zero_duration_rejected(self):
        with self.assertRaises(ValueError):
            summarize_ffprobe({'format': {'duration': '0'}, 'streams': [{'codec_type': 'video'}]})
    def test_ffprobe_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = probe_video(Path(tmp) / 'missing.mp4', ffprobe='this_binary_is_missing_12345')
            self.assertEqual(r['probe_status'], 'PROBE_FAILED')
    def test_no_videos_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = inventory(Path(tmp), ffprobe_exe='fake_ffprobe')
            self.assertEqual(r['status'], 'NO_VIDEO_FILES')
            self.assertTrue((Path(tmp) / 'reports/local_video_inventory.json').exists())
    def test_inventory_with_fake_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            media=root/'datasets/custom_videos/development/test.mp4'
            media.parent.mkdir(parents=True)
            media.write_bytes(b'dummy')
            r=inventory(root, probe=lambda f, e: {'probe_status': 'PROBED_UNVERIFIED','duration_seconds': 12.0}, ffprobe_exe='fake')
            self.assertEqual(r['status'], 'PROBED_UNVERIFIED')
            self.assertEqual(r['entries'][0]['duration_seconds'],12)
    def test_missing_ffprobe_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            media=root/'datasets/fpvsum/videos/test.mov'
            media.parent.mkdir(parents=True)
            media.write_bytes(b'file')
            r=inventory(root, ffprobe_exe='')
            self.assertEqual(r['status'],'FFPROBE_NOT_INSTALLED')
    def test_inventory_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): inventory(Path(tmp), limit=0)


class TestOrchestrator(unittest.TestCase):
    def test_runs_all_steps_even_if_one_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'scripts').mkdir()
            for _,rel in PIPELINE:
                p=root/rel
                p.write_text('import sys\nprint("step invoked")\nsys.exit(1)\n' if rel.endswith('acquire_metadata.py') else 'print("step invoked")\n',encoding='utf-8')
            code=run_pipeline(root)
            self.assertEqual(code,2)
            status=json.loads((root/'_state/dataset_setup_latest.json').read_text(encoding='utf-8'))
            self.assertEqual(len(status['steps']),len(PIPELINE))
            self.assertEqual(status['status'],'INCOMPLETE')
            self.assertFalse(status['original_media_downloaded'])
    def test_success_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'scripts').mkdir()
            for _,rel in PIPELINE:
                (root/rel).write_text('print("ok")\n',encoding='utf-8')
            self.assertEqual(run_pipeline(root),0)
            status=json.loads((root/'_state/dataset_setup_latest.json').read_text(encoding='utf-8'))
            self.assertEqual(status['status'],'METADATA_READY')


if __name__=='__main__': unittest.main()
