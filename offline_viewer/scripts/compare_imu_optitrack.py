#!/usr/bin/env python3
"""Express synchronized IMU/OptiTrack orientations about the same RB2 origin.

Translation comes ONLY from OptiTrack. IMU does not supply absolute position.
Rotational hand-eye alignment estimates sensor->RB and magnetic-world->mocap
rotations from multi-axis motion, or reuses an explicit calibration JSON.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def load_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def pose_rotation(row, prefix=''):
    q = np.array([float(row[prefix+k]) for k in ('qx', 'qy', 'qz', 'qw')])
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-10:
        raise ValueError('invalid quaternion')
    return Rotation.from_quat(q)


def cad_to_rb(path):
    doc = yaml.safe_load(path.read_text())
    section = doc['probe_stl_reference']
    if not section.get('attach_to_rigid_body'):
        raise ValueError('CAD transform is relative to tip, not rigid body origin')
    if 'CAGE_export' not in section['stl_path']:
        raise ValueError('Expected CAGE_export calibration for rigid body 5')
    if section.get('auto_fit_to_tip') or section.get('fit_marker_surface_offset'):
        raise ValueError('Save the final offline_viewer transform before exporting')
    for field in ('manual_tip_pivot_rpy_deg', 'manual_centroid_shift_m'):
        if np.linalg.norm(section.get(field, [0, 0, 0])) > 1e-12:
            raise ValueError('Bake manual CAD corrections into the saved transform first')
    matrix = np.eye(4)
    # Same order as offline_viewer::rotateEuler: Rz(yaw)*Ry(pitch)*Rx(roll).
    matrix[:3, :3] = Rotation.from_euler('xyz', section['rpy_rad']).as_matrix()
    matrix[:3, 3] = section['translation_m']
    if not np.isfinite(matrix).all():
        raise ValueError('invalid CAD-to-RB transform')
    return matrix


def estimate_alignment(rb, imu):
    if len(rb) < 12:
        raise ValueError('at least 12 synchronized orientations required')
    # A X = X B, where X maps sensor axes to RB2 axes. Relative rotation
    # vectors obey rotvec(A) = X rotvec(B). Multi-axis excitation is essential.
    ids = np.unique(np.linspace(0, len(rb)-1, min(len(rb), 120)).astype(int))
    left, right = [], []
    for step in (1, max(2, len(ids)//8), max(3, len(ids)//3)):
        for i in range(len(ids)-step):
            a, b = ids[i], ids[i+step]
            va = (rb[a].inv()*rb[b]).as_rotvec()
            vb = (imu[a].inv()*imu[b]).as_rotvec()
            if min(np.linalg.norm(va), np.linalg.norm(vb)) >= np.deg2rad(3):
                left.append(va)
                right.append(vb)
    if len(left) < 6:
        raise ValueError('insufficient rotation; acquire motion about multiple axes')
    spectrum = np.linalg.svd(np.asarray(right), compute_uv=False)
    if spectrum[1] < 0.1*spectrum[0]:
        raise ValueError('single-axis motion cannot identify sensor-to-RB rotation')
    rb_imu, _ = Rotation.align_vectors(np.asarray(left), np.asarray(right))
    world_magnetic_samples = rb * rb_imu * imu.inv()
    world_magnetic = world_magnetic_samples.mean()
    predicted = world_magnetic * imu * rb_imu.inv()
    errors = np.rad2deg((rb.inv()*predicted).magnitude())
    if np.percentile(errors, 95) > 5.0:
        raise ValueError('orientation alignment residual exceeds 5 degrees (p95)')
    return rb_imu, world_magnetic, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--alignment', type=Path,
                        help='Defaults to the immutable session calibration')
    parser.add_argument('--orientation-calibration', type=Path,
                        help='Reuse R_rb_imu and R_world_magnetic from a prior report')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.session
    output = args.output or root/'imu/common_frame'
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status='unavailable', common_origin='optitrack_rigid_body_2_origin',
                  position_source='OptiTrack only; not an IMU position estimate',
                  orientation_axes='rigid_body_2', world_frame='optitrack_world',
                  centroid_policy='do not substitute visible-marker centroid',
                  physical_imu_translation_required=False)
    alignment = args.alignment or root/'calibration/phantom_alignment.yaml'
    try:
        matrix = cad_to_rb(alignment)
        report.update(T_rb2_cad=matrix.tolist(), alignment_source=str(alignment),
                      alignment_sha256=hashlib.sha256(alignment.read_bytes()).hexdigest())
        mocap = {}
        for row in load_rows(root/'mocap/rigid_bodies_by_frame.csv'):
            if (row['role'] == 'probe' and row['rigid_body_name'] == '2'
                    and row['method'] == 'interpolated' and row['pose_valid'] == '1'):
                mocap[row['frame_index']] = row
        paired = []
        for row in load_rows(root/'imu/imu_by_frame.csv'):
            other = mocap.get(row['frame_index'])
            if row['imu_valid'] != '1' or row['clock_mapping_valid'] != '1' or other is None:
                continue
            if int(row['association_timestamp_ns']) != int(other['frame_synchronized_timestamp_ns']):
                continue
            try:
                ir, mr = pose_rotation(row), pose_rotation(other)
                position = np.array([float(other[k]) for k in ('x', 'y', 'z')])
                if not np.isfinite(position).all():
                    continue
            except ValueError:
                continue
            paired.append((row, other, ir.as_quat(), mr.as_quat()))
        report['paired_samples'] = len(paired)
        if not paired:
            raise ValueError('no synchronized valid IMU / rigid body 5 samples')
        imu = Rotation.from_quat(np.array([p[2] for p in paired]))
        rb = Rotation.from_quat(np.array([p[3] for p in paired]))
        if args.orientation_calibration:
            calibration = json.loads(args.orientation_calibration.read_text())
            if (calibration.get('status') != 'valid' or
                    calibration.get('common_origin') != report['common_origin']):
                raise ValueError('orientation calibration is not valid')
            rb_imu = Rotation.from_quat(calibration['q_rb2_imu_xyzw'])
            world_magnetic = Rotation.from_quat(calibration['q_world_magnetic_xyzw'])
            errors = np.rad2deg((rb.inv()*world_magnetic*imu*rb_imu.inv()).magnitude())
            source = str(args.orientation_calibration)
        else:
            rb_imu, world_magnetic, errors = estimate_alignment(rb, imu)
            source = 'estimated_from_this_session; residuals_are_in_sample'
        predicted = world_magnetic*imu*rb_imu.inv()
        report.update(status='valid', orientation_calibration_source=source,
                      q_rb2_imu_xyzw=rb_imu.as_quat().tolist(),
                      q_world_magnetic_xyzw=world_magnetic.as_quat().tolist(),
                      orientation_residual_median_deg=float(np.median(errors)),
                      orientation_residual_p95_deg=float(np.percentile(errors, 95)),
                      T_cad_imu_rotation=(Rotation.from_matrix(matrix[:3,:3]).inv()*rb_imu).as_matrix().tolist())
        columns = ['frame_index','timestamp_ns','common_x_m','common_y_m','common_z_m']
        columns += [prefix+k for prefix in ('optitrack_', 'imu_aligned_') for k in ('qx','qy','qz','qw')]
        columns += ['orientation_error_deg']
        with (output/'trajectory.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for i, (sample, pose, _, _) in enumerate(paired):
                row = dict(frame_index=sample['frame_index'], timestamp_ns=sample['association_timestamp_ns'],
                           common_x_m=pose['x'], common_y_m=pose['y'], common_z_m=pose['z'],
                           orientation_error_deg=errors[i])
                for prefix, quat in [('optitrack_',rb[i].as_quat()), ('imu_aligned_',predicted[i].as_quat())]:
                    row.update(zip([prefix+k for k in ('qx','qy','qz','qw')], quat))
                writer.writerow(row)
    except (OSError, ValueError, KeyError) as error:
        report['reason'] = str(error)
        # Never leave a previous successful trajectory alongside an invalid report.
        (output/'trajectory.csv').unlink(missing_ok=True)
    (output/'alignment.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'IMU/OptiTrack common frame: {report["status"]}; {output}')


if __name__ == '__main__':
    main()
