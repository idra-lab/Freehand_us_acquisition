import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi import HTTPException
from backend.app import DataManager, EpisodeAnnotations, assign_indices_by_segments


class ExportTests(unittest.TestCase):
    def test_repeat_export_and_source_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'input'
            (root / 'meta').mkdir(parents=True)
            (root / 'data/chunk-000').mkdir(parents=True)
            info = {'features': {}}
            (root / 'meta/info.json').write_text(json.dumps(info))
            source = root / 'data/chunk-000/file-000.parquet'
            pd.DataFrame({'episode_index': [0]*4, 'timestamp': [0., 1., 2., 3.]}).to_parquet(source)
            original = source.read_bytes()
            for name in ('videos', 'depth', 'pointclouds'):
                (root / name).mkdir()
                (root / name / 'asset').write_bytes(b'original')
            manager = DataManager()
            manager.dataset_root = root
            manager.info = info
            manager.annotations = {0: EpisodeAnnotations(subtasks=[{'start': 1., 'end': 2., 'label': 'visible'}])}
            out = Path(tmp) / 'export'
            for copy_assets in (False, False, True, False):
                manager.export_dataset(str(out), copy_videos=copy_assets)
                self.assertEqual(pd.read_parquet(out/'data/chunk-000/file-000.parquet').subtask_index.tolist(), [-1, 0, 0, -1])
                for name in ('videos', 'depth', 'pointclouds'):
                    self.assertEqual((out/name/'asset').read_bytes(), b'original')
                    self.assertEqual((root/name/'asset').read_bytes(), b'original')
            for invalid in (root, root/'nested', root.parent):
                with self.assertRaises(HTTPException):
                    manager.export_dataset(str(invalid))
            alias = Path(tmp) / 'alias'
            alias.symlink_to(root, target_is_directory=True)
            with self.assertRaises(HTTPException):
                manager.export_dataset(str(alias))
            self.assertEqual(source.read_bytes(), original)

    def test_unannotated_gaps_stay_unknown(self):
        segments = [{'start': 1, 'end': 2, 'label': 'a'}, {'start': 4, 'end': 5, 'label': 'b'}]
        result = assign_indices_by_segments(pd.Series([0, 1, 2, 3, 4, 5, 6]), segments, {'a': 0, 'b': 1}, 'label')
        self.assertEqual(result, [-1, 0, -1, -1, 1, 1, -1])


if __name__ == '__main__':
    unittest.main()
