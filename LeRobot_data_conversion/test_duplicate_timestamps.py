import csv
import tempfile
import unittest
from pathlib import Path

from session_to_lerobot import inspect


class DuplicateTimestampTests(unittest.TestCase):
    def session(self, root, stamps, invalid_first=False):
        frames, poses = [], []
        for i, stamp in enumerate(stamps):
            (root / f'{i}.pgm').write_bytes(b'fixture')
            frames.append(dict(frame_index=i, path=f'{i}.pgm', dataset_valid=1))
            poses.append(dict(frame_index=i, role='probe', rigid_body_name='2',
                              pose_valid=int(not (invalid_first and i == 0)),
                              frame_synchronized_timestamp_ns=stamp,
                              x=i, y=0, z=0, qx=0, qy=0, qz=0, qw=1))
        for name, data in [('clarius/processed/frame_metadata.csv', frames),
                           ('mocap/rigid_bodies_by_frame.csv', poses)]:
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=data[0])
                writer.writeheader()
                writer.writerows(data)

    def test_first_kept_and_all_later_duplicates_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.session(root, [1000000000, 1000000000, 1000000000, 1100000000])
            records, report = inspect(root)
            self.assertEqual([r['index'] for r in records], [0, 3])
            self.assertEqual(report['rejected']['duplicate_association_timestamp'], 2)
            self.assertEqual([r['discarded_source_frame_index'] for r in
                              report['duplicate_timestamp_frames']], [1, 2])
            self.assertTrue(all(r['first_source_frame_index'] == 0 for r in
                                report['duplicate_timestamp_frames']))
            self.assertTrue((root / '1.pgm').exists())

    def test_invalid_first_is_not_replaced_by_second(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.session(root, [1000000000, 1000000000, 1100000000], True)
            records, report = inspect(root)
            self.assertEqual([r['index'] for r in records], [2])
            self.assertEqual(report['rejected']['invalid_probe_pose'], 1)
            self.assertEqual(report['rejected']['duplicate_association_timestamp'], 1)

    def test_backwards_time_still_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.session(root, [1100000000, 1000000000])
            with self.assertRaisesRegex(ValueError, 'strictly increasing'):
                inspect(root)


if __name__ == '__main__':
    unittest.main()
