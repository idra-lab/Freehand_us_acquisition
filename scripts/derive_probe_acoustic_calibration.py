#!/usr/bin/env python3
"""Add an image-to-CAD-linear-array transform to the probe calibration bundle.

The named CAD frame defines this reference; it does not independently measure
an acoustic phase centre. Re-run after changing the CAD-to-rigid-body fit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[1]


def rigid(matrix, label):
    value = np.asarray(matrix, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1, atol=1e-7, rtol=0)):
        raise ValueError(f'{label} must be a proper rigid 4x4 transform')
    return value


def derive(rb_from_image, rb_from_cad, cad_from_acoustic):
    rb_from_image = rigid(rb_from_image, 'RB_T_image')
    rb_from_acoustic = rigid(rb_from_cad, 'RB_T_CAD') @ rigid(cad_from_acoustic, 'CAD_T_acoustic')
    acoustic_from_image = np.linalg.solve(rb_from_acoustic, rb_from_image)
    error = float(np.max(np.abs(rb_from_acoustic @ acoustic_from_image - rb_from_image)))
    if error > 1e-9:
        raise ValueError('Transform composition verification failed')
    return acoustic_from_image, rb_from_acoustic, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, default=ROOT/'calibration/probe_image_plane/palhd3/image_to_rigid_body.json')
    parser.add_argument('--alignment', type=Path, default=ROOT/'offline_viewer/config/phantom_alignment.yaml')
    parser.add_argument('--cad-frames', type=Path, default=ROOT/'offline_viewer/assets/probe/palhd3_export/palhd3_frames.json')
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    config = yaml.safe_load(args.alignment.read_text())
    cad = json.loads(args.cad_frames.read_text())
    if calibration['source_frame'] != 'image_center' or calibration['target_frame'] != 'optitrack_rigid_body' or calibration['translation_unit'] != 'mm':
        raise ValueError('Expected image-centre-to-OptiTrack calibration in mm')
    if cad['units'] != 'mm':
        raise ValueError('CAD frames must use mm')
    frame = cad['reference_frames']['linear_array']
    if frame['parent_frame'] != cad['mesh_frame']:
        raise ValueError('Array frame and fitted mesh must share the same CAD parent')
    fit = config['probe_stl_reference']
    if not fit.get('attach_to_rigid_body', False):
        raise ValueError('CAD fit must be relative to rigid body')
    # Reject view-only changes that would make the saved fit ambiguous.
    for key in ('manual_tip_pivot_rpy_deg', 'manual_centroid_shift_m'):
        if not np.allclose(fit.get(key, [0,0,0]), 0):
            raise ValueError(f'Commit {key} into the CAD fit before deriving calibration')
    rb_cad = np.eye(4)
    rb_cad[:3,:3] = Rotation.from_euler('xyz', fit['rpy_rad']).as_matrix()
    rb_cad[:3,3] = np.asarray(fit['translation_m']) * 1000
    cad_acoustic = rigid(frame['transform_4x4_mm'], 'CAD_T_acoustic')
    result, rb_acoustic, error = derive(calibration['matrix'], rb_cad, cad_acoustic)
    calibration.setdefault('derived_frames', {})['cad_acoustic_center'] = {
        'source_frame': 'image_center',
        'target_frame': 'cad_linear_array',
        'cad_object': frame['blender_object'],
        'definition': 'Acoustic-center reference is the existing CAD Linear_Array_Frame, including its full orientation; not an independently measured acoustic phase centre.',
        'translation_unit': 'mm',
        'matrix': result.tolist(),
        'rigid_body_T_acoustic_center': rb_acoustic.tolist(),
        'rigid_body_T_cad': rb_cad.tolist(),
        'cad_T_acoustic_center': cad_acoustic.tolist(),
        'composition': 'RB_T_image = RB_T_acoustic_center @ acoustic_center_T_image',
        'max_composition_error': error,
        'source_alignment': str(args.alignment.resolve()),
        'source_alignment_sha256': hashlib.sha256(args.alignment.read_bytes()).hexdigest(),
        'source_cad_frames': str(args.cad_frames.resolve()),
        'source_cad_frames_sha256': hashlib.sha256(args.cad_frames.read_bytes()).hexdigest(),
        'regenerate_after': 'Any change to rigid-body definition, CAD fit, CAD reference frame, or image calibration',
    }
    args.calibration.write_text(json.dumps(calibration, indent=2)+'\n')
    print('Image -> CAD acoustic-center reference (mm):')
    print(result)
    print(f'Composition error: {error:.3g}; saved {args.calibration}')


if __name__ == '__main__':
    main()
