#!/usr/bin/env python3
"""Compare sampled LeRobot reconstructions with archived ROS 2 clouds, read-only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pyarrow.dataset as ds
from scipy.spatial import cKDTree
from generate_pointclouds import read_rows, reconstruct, scalar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_root', type=Path)
    parser.add_argument('acquisition_root', type=Path)
    parser.add_argument('--samples', type=int, default=3, help='Per session and camera')
    parser.add_argument('--report', type=Path, help='Optional JSON report; by default print results only')
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    results = []
    for root in sorted(args.dataset_root.glob('session_*')):
        features = json.loads((root/'meta/info.json').read_text())['features']
        original = args.acquisition_root/root.name
        with (original/'realsense/pointclouds/all_frames.csv').open() as stream:
            manifest = {(r['camera'], int(r['depth_timestamp_ns'])): r for r in csv.DictReader(stream)}
        for camera in ['d415', 'd435']:
            prefix = f'observation.meta.{camera}_'
            columns = ['episode_index', 'frame_index', prefix+'depth_stamp_ns', prefix+'depth_valid', prefix+'depth_pose_valid']
            rows = ds.dataset(str(root/'data'), format='parquet').to_table(columns=columns).to_pylist()
            eligible = [r for r in rows if scalar(r[prefix+'depth_valid']) and scalar(r[prefix+'depth_pose_valid'])
                        and (camera, int(scalar(r[prefix+'depth_stamp_ns']))) in manifest]
            if not eligible:
                raise ValueError(f'No reference matches: {root.name} {camera}')
            for index in np.unique(np.linspace(0, len(eligible)-1, args.samples, dtype=int)):
                selection = eligible[index]
                row = next(read_rows(root, camera, int(scalar(selection['episode_index'])), int(scalar(selection['frame_index']))))
                reference = manifest[camera, int(scalar(row[prefix+'depth_stamp_ns']))]
                with np.load(original/reference['path']) as cloud:
                    expected = cloud['xyz']
                actual = reconstruct(row, features, root, camera)
                # Compare both directions even if a projection-boundary pixel changes the count.
                a = cKDTree(expected).query(actual, workers=2)[0]
                b = cKDTree(actual).query(expected, workers=2)[0]
                world = reconstruct(row, features, root, camera, reference='world')
                t = np.asarray(row[f'observation.meta.world_from_{camera}_depth']).reshape(4, 4)
                expected_world = (expected.astype(np.float64) @ t[:3, :3].T + t[:3, 3]).astype(np.float32)
                world_dist = cKDTree(expected_world).query(world, workers=2)[0]
                result = dict(session=root.name, camera=camera,
                              episode=int(scalar(row['episode_index'])), frame=int(scalar(row['frame_index'])),
                              depth_stamp_ns=int(scalar(row[prefix+'depth_stamp_ns'])),
                              reference_path=reference['path'], reconstructed_points=len(actual), ros2_points=len(expected),
                              count_difference=len(actual)-len(expected),
                              bidirectional_mean_mm=float((a.mean()+b.mean())*500),
                              bidirectional_max_mm=float(max(a.max(), b.max())*1000),
                              within_0_1mm_fraction=float(min((a <= 0.0001).mean(), (b <= 0.0001).mean())),
                              world_max_mm=float(world_dist.max()*1000))
                result['passed'] = (result['within_0_1mm_fraction'] >= 0.9999 and
                                    abs(len(actual)-len(expected))/len(expected) <= 0.0001)
                results.append(result)
                print(json.dumps(result), flush=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(dict(samples=results, passed=bool(results) and all(r['passed'] for r in results)), indent=2)+'\n')
    if not results or not all(r['passed'] for r in results):
        raise SystemExit('Comparison failed; see printed results')


if __name__ == '__main__':
    main()
