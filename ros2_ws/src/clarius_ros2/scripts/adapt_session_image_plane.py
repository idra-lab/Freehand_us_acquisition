#!/usr/bin/env python3
"""Adapt only a session's US calibration to constant recorded image geometry."""
import argparse
import copy
import json
import math
from pathlib import Path
import re

import numpy as np
import yaml


def write_json(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def adapt(session):
    session = Path(session).resolve()
    folder = session / 'calibration'
    report_path = folder / 'image_plane_adaptation.json'
    metadata = json.loads((session / 'session.json').read_text())
    imaging = metadata.get('imaging_parameters', {})
    observed = imaging.get('observed_from_stream', {})
    keys = ('image_width_px', 'image_height_px', 'pixel_spacing_mm',
            'origin_x_microns', 'origin_y_microns', 'depth_mm')
    report = dict(status='skipped', sound_speed_policy='recorded spacing and origin only; no additional sound-speed scaling',
                  requested_speed_of_sound_m_s=imaging.get('requested_by_recorder', {}).get('speed_of_sound_m_s'))
    def skip(reason):
        report['reason'] = reason
        write_json(report_path, report)
        return report
    if not folder.is_dir():
        report['reason'] = 'No session calibration snapshot to adapt'
        return report
    if not observed.get('frames_observed'):
        return skip('No observed image geometry')
    if any(observed.get(k + '_varied_during_sweep') is not False for k in keys):
        return skip('Image geometry varies or its constancy is unknown; retain per-frame correction')
    try:
        width, height = float(observed['image_width_px']), float(observed['image_height_px'])
        spacing = float(observed['pixel_spacing_mm'])
        ox, oy = float(observed['origin_x_microns']) / 1000, float(observed['origin_y_microns']) / 1000
        if not all(math.isfinite(x) for x in (width, height, spacing, ox, oy)) or min(width, height, spacing) <= 0:
            raise ValueError('Invalid geometry')
        if not width.is_integer() or not height.is_integer():
            raise ValueError('Noninteger image dimensions')
    except (KeyError, TypeError, ValueError):
        return skip('Incomplete or invalid recorded image geometry')
    center = np.array([ox + (width-1)*spacing/2, oy + (height-1)*spacing/2, 0.])
    alignment = folder / 'phantom_alignment.yaml'
    text = alignment.read_text()
    config = yaml.safe_load(text)['probe_image_plane']
    if config.get('reference_frame') != 'rigid_body':
        return skip('Only rigid-body image calibration is supported')
    calibration = Path(config['calibration_file'])
    if not calibration.is_absolute():
        calibration = folder / calibration
    calibration = calibration.resolve()
    if not calibration.is_relative_to(folder):
        raise ValueError('Refusing to change calibration outside this session')
    current = json.loads(calibration.read_text())
    reference_path = folder / 'probe_image_plane_reference.json'
    base = json.loads(reference_path.read_text()) if reference_path.exists() else current
    matrix = np.asarray(base['matrix'], dtype=float)
    reference_center = np.asarray(base['reference_image_geometry']['image_center_from_probe_origin_mm'], dtype=float)
    if matrix.shape != (4, 4) or reference_center.shape != (3,) or not np.isfinite(matrix).all() or not np.isfinite(reference_center).all():
        raise ValueError('Invalid reference calibration')
    # Shift image-centred coordinates; never scale or refit the physical transform.
    shift = np.eye(4)
    shift[:3, 3] = center - reference_center
    target = matrix @ shift
    output = copy.deepcopy(base)
    output['matrix'] = target.tolist()
    for derived in output.get('derived_frames', {}).values():
        if derived.get('source_frame') == 'image_center' and 'matrix' in derived:
            derived['matrix'] = (np.asarray(derived['matrix']) @ shift).tolist()
    geometry = dict(model='linear_pixel_origin', width_px=int(width), height_px=int(height),
                    spacing_mm=[spacing, spacing], origin_x_microns=ox*1000, origin_y_microns=oy*1000,
                    image_center_from_probe_origin_mm=center.tolist())
    output['reference_image_geometry'] = geometry
    output['matrix_role'] = 'Session image-centre matrix; per-frame correction is relative to the session reference geometry.'
    output['session_geometry_adapted'] = True
    # Preserve lightweight-reader-compatible YAML formatting and unrelated settings.
    section = re.search(r'(?m)^probe_image_plane:\s*\n(?:[ \t].*\n|\n|#.*\n)*', text)
    if not section:
        raise ValueError('Missing image-plane YAML section')
    block = section.group()
    for key, value in {'translation_m': (target[:3, 3]/1000).tolist(),
                       'reference_image_center_from_probe_origin_m': (center/1000).tolist()}.items():
        line = '  ' + key + ': ' + json.dumps(value) + '\n'
        block, count = re.subn(r'(?m)^  ' + key + r':[^\n]*\n', lambda _: line, block)
        if count != 1:
            raise ValueError('Missing or duplicate YAML field: ' + key)
    new_text = text[:section.start()] + block + text[section.end():]
    # Check that YAML rotation/axis conventions and JSON describe the same transform.
    cfg = yaml.safe_load(new_text)['probe_image_plane']
    roll, pitch, yaw = cfg['rpy_rad']
    cr,sr,cp,sp,cy,sy = math.cos(roll),math.sin(roll),math.cos(pitch),math.sin(pitch),math.cos(yaw),math.sin(yaw)
    rotation = np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                         [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
    axes = np.diag([-1 if cfg.get('flip_lr') else 1,-1 if cfg.get('flip_ud') else 1,1])
    if cfg.get('swap_axes'): axes = axes[[1,0,2]]
    if not np.allclose(rotation @ axes, matrix[:3,:3], atol=1e-8):
        raise ValueError('YAML and JSON calibration rotations disagree')
    current_center = np.asarray(current['reference_image_geometry']['image_center_from_probe_origin_mm'])
    changed = not (np.allclose(current['matrix'], target, atol=1e-10, rtol=0)
                   and np.allclose(current_center, center, atol=1e-10, rtol=0)
                   and np.allclose(config['translation_m'], target[:3,3]/1000, atol=1e-12, rtol=0)
                   and np.allclose(config['reference_image_center_from_probe_origin_m'], center/1000, atol=1e-12, rtol=0)
                   and current.get('reference_image_geometry') == geometry)
    if changed:
        if not reference_path.exists(): write_json(reference_path, base)
        write_json(calibration, output)
        temp = alignment.with_name(alignment.name + '.tmp')
        temp.write_text(new_text)
        temp.replace(alignment)
        manifest_path = folder / 'calibration_manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            files = manifest.setdefault('files', {})
            files[reference_path.name] = {'role': 'reference before session geometry adaptation'}
            files.setdefault(calibration.name, {})['session_geometry_adapted'] = True
            for name in (calibration.name, alignment.name):
                files.setdefault(name, {}).pop('sha256', None)
            write_json(manifest_path, manifest)
    report.update(status='adapted' if changed else 'unchanged',
                  reference_image_center_mm=reference_center.tolist(), session_image_center_mm=center.tolist(),
                  translation_mm=target[:3,3].tolist(), geometry=geometry,
                  double_correction_prevention='YAML and JSON reference centres both updated; same frame geometry gives zero additional shift')
    write_json(report_path, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    print(json.dumps(adapt(parser.parse_args().session), indent=2))
