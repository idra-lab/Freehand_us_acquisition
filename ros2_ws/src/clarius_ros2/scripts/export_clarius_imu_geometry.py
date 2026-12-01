#!/usr/bin/env python3
"""Verify unchanged CAD placement and export only explicitly located IMU frames."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree


def vertices(path):
    dtype = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)),
                      ('attribute', '<u2')])
    with path.open('rb') as stream:
        stream.seek(80)
        count = int.from_bytes(stream.read(4), 'little')
    if path.stat().st_size != 84 + count * 50:
        raise ValueError(f'Expected binary STL: {path}')
    return np.fromfile(path, dtype=dtype, offset=84)['vertices'].reshape(-1, 3)


def transform(position, xyzw):
    q = np.asarray(xyzw, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('Invalid quaternion')
    x, y, z, w = q / np.linalg.norm(q)
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    matrix[:3, 3] = position
    if not np.isfinite(matrix).all():
        raise ValueError('Invalid translation')
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--frame-metadata', type=Path,
                        help='Optional recorded frame_metadata.csv for transform selection')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else (args.config.resolve().parent / path).resolve()
    source, cage = (resolve(config[k]) for k in ('reference_mesh', 'cage_mesh'))
    source_vertices, cage_vertices = vertices(source), vertices(cage)
    # All vertices, not a bounding box or a sparse visual comparison.
    distances = cKDTree(cage_vertices).query(source_vertices)[0]
    if distances.max() > 1e-4:
        raise ValueError('CLARIUS vertices do not coincide with CAGE; do not recenter')
    placement = transform(**{
        'position': config['T_cage_clarius']['translation_m'],
        'xyzw': config['T_cage_clarius']['quaternion_xyzw']})
    if not np.allclose(placement, np.eye(4), atol=1e-12):
        raise ValueError('Already-overlapping meshes must retain identity placement')
    report = {
        'reference_mesh': str(source), 'cage_mesh': str(cage),
        'reference_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'cage_sha256': hashlib.sha256(cage.read_bytes()).hexdigest(),
        'vertices_checked': len(source_vertices),
        'maximum_vertex_distance_mm': float(distances.max()),
        'T_cage_clarius': placement.tolist(),
        'body_frame': config['body_frame'],
        'geometry_complete': True, 'arrays': {}}
    for name, array in config['arrays'].items():
        entry = {'frame_id': array['frame_id'], 'parent_frame': config['body_frame'],
                 'reference_model': array['reference_model'],
                 'imu_offset_m': array['imu_offset_m']}
        if array['translation_m'] is None or array['quaternion_xyzw'] is None:
            if array['quaternion_xyzw'] is not None:
                rotation = transform([0, 0, 0], array['quaternion_xyzw'])[:3, :3]
                entry['R_cad_clarius'] = rotation.tolist()
                entry['imu_offset_in_cad_m'] = (rotation @ array['imu_offset_m']).tolist()
                entry['status'] = 'missing_acoustic_array_center_in_CAD'
            else:
                entry['status'] = 'missing_acoustic_array_center_and_axes_in_CAD'
            report['geometry_complete'] = False
        else:
            body_array = transform(array['translation_m'], array['quaternion_xyzw'])
            array_imu = transform(array['imu_offset_m'], [0, 0, 0, 1])
            entry.update(status='configured', T_body_array=body_array.tolist(),
                         T_array_imu=array_imu.tolist(),
                         T_cage_imu=(placement @ body_array @ array_imu).tolist())
        report['arrays'][name] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    if args.frame_metadata:
        target = args.output.with_name(args.output.stem + '_by_frame.csv')
        if target.resolve() == args.frame_metadata.resolve():
            raise ValueError('Output must not overwrite frame metadata')
        matrix_columns = [f'T_cage_imu_{i}{j}' for i in range(4) for j in range(4)]
        with args.frame_metadata.open() as source_csv, target.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=[
                'frame_index', 'clarius_timestamp_ns', 'active_array',
                'imu_transform_valid', 'reason'] + matrix_columns)
            writer.writeheader()
            for frame in csv.DictReader(source_csv):
                active = frame.get('active_array', 'unknown')
                array = report['arrays'].get(active)
                valid = array is not None and array['status'] == 'configured'
                row = dict(frame_index=frame['frame_index'],
                           clarius_timestamp_ns=frame.get('clarius_timestamp_ns', ''),
                           active_array=active, imu_transform_valid=int(valid),
                           reason='configured' if valid else
                           ('unknown_array' if array is None else array['status']))
                if valid:
                    row.update(zip(matrix_columns, np.asarray(array['T_cage_imu']).flat))
                writer.writerow(row)
    print(f'Verified {len(source_vertices)} vertices; geometry_complete='
          f'{report["geometry_complete"]}; {args.output}')


if __name__ == '__main__':
    main()
