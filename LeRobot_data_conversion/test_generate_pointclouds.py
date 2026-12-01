"""Small independent geometry and invalid-data checks."""
import io
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from generate_pointclouds import reconstruct, write_cloud, GeometryCache, bounded_map


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        depth = np.zeros((4, 8), dtype=np.uint16)
        depth[:2, :2] = [[0, 1000], [2000, 3000]]
        Image.fromarray(depth).save(buffer, format='PNG')
        p = 'observation.meta.d415_'
        self.row = {'observation.images.d415_depth': {'bytes': buffer.getvalue()},
                    p+'depth_valid': 1, p+'depth_pose_valid': 1,
                    p+'depth_intrinsics': np.eye(3).ravel(), p+'color_intrinsics': np.eye(3).ravel(),
                    p+'depth_distortion': [0]*5, p+'color_distortion': [0]*5,
                    p+'depth_from_color': np.eye(4).ravel()}
        pose = np.eye(4); pose[:3, 3] = [1, 2, 3]
        self.row['observation.meta.world_from_d415_depth'] = pose.ravel()
        self.features = {'observation.images.d415_depth': {'shape': [4, 8, 1], 'info': {'depth_unit': 'mm'}},
                         'observation.images.d415': {'shape': [2, 1, 3]}}

    def cloud(self, **kwargs):
        return reconstruct(self.row, self.features, '.', 'd415', **kwargs)

    def test_units_zero_depth_and_projection_mask(self):
        np.testing.assert_allclose(self.cloud(keep_untextured=True), [[1, 0, 1], [0, 2, 2], [3, 3, 3]])
        np.testing.assert_allclose(self.cloud(), [[0, 2, 2]])
        np.testing.assert_allclose(self.cloud(keep_untextured=True, max_depth_m=1), [[1, 0, 1]])

    def test_world_pose_and_invalid_flags(self):
        np.testing.assert_allclose(self.cloud(reference='world'), [[1, 4, 5]])
        self.row['observation.meta.d415_depth_pose_valid'] = 0
        self.assertIsNone(self.cloud(reference='world'))
        self.assertIsNotNone(self.cloud())
        self.row['observation.meta.d415_depth_valid'] = 0
        self.assertIsNone(self.cloud())

    def test_reject_distortion(self):
        self.row['observation.meta.d415_depth_distortion'] = [0.1, 0, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'distortion'):
            self.cloud()

    def test_worker_reuse_and_calibration_change(self):
        rows = []
        expected = []
        for i in range(10):
            row = copy.deepcopy(self.row)
            k = np.eye(3)
            k[1, 1] = 1 if i < 5 else 2
            row['observation.meta.d415_depth_intrinsics'] = k.ravel()
            rows.append(row)
            expected.append(np.array([[0, 2 / k[1, 1], 2]], dtype=np.float32))
        for workers in (1, 4):
            with GeometryCache() as geometry:
                def process(row):
                    return reconstruct(row, self.features, '.', 'd415', geometry=geometry)
                results = list(bounded_map(process, rows, workers))
                self.assertLessEqual(len(geometry.contexts), workers)
            self.assertFalse(geometry.contexts)
            for actual, wanted in zip(results, expected):
                np.testing.assert_array_equal(actual, wanted)

    def test_worker_failure_propagates_and_closes_contexts(self):
        bad = copy.deepcopy(self.row)
        bad['observation.meta.d415_depth_distortion'] = [0.1, 0, 0, 0, 0]
        geometry = GeometryCache()
        with self.assertRaisesRegex(ValueError, 'distortion'):
            with geometry:
                def process(row):
                    return reconstruct(row, self.features, '.', 'd415', geometry=geometry)
                list(bounded_map(process, [self.row, bad, self.row], 4))
        self.assertFalse(geometry.contexts)

    def test_output_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'cloud.npz'
            xyz = self.cloud()
            write_cloud(path, xyz, {'units': 'm'})
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved['xyz'], xyz)
                self.assertEqual(saved['units'].item(), 'm')
            with self.assertRaises(FileExistsError):
                write_cloud(path, xyz, {})
            path = Path(folder)/'cloud.ply'
            write_cloud(path, xyz, {'reference_frame': 'd415_depth_optical_frame'})
            payload = path.read_bytes().split(b'end_header\n', 1)[1]
            np.testing.assert_array_equal(np.frombuffer(payload, dtype='<f4').reshape(-1, 3), xyz)


if __name__ == '__main__':
    unittest.main()
