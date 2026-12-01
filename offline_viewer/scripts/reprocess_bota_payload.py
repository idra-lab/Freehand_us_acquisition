#!/usr/bin/env python3
"""Recompute gravity compensation from original wrench and OptiTrack pose CSVs.

Uses the multipose calibration convention: R_world_sensor.T @ gravity_world,
F_g = mass*g_sensor, T_g = com_sensor cross F_g. No fitted axis mapping.
An explicit known-unloaded tare interval is required; contact frames must not
be used to estimate bias. Output contains only force data, leaving media paths
and the original session intact. Inertia is metadata, not dynamic compensation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def stamp(rows, prefix='ros_receive'):
    return np.array([int(r[prefix+'_sec'])*10**9 + int(r[prefix+'_nanosec'])
                     for r in rows], dtype=np.int64)


def vector(rows, prefix, suffix='', axes='xyz'):
    return np.array([[float(r[prefix+a+suffix]) for a in axes] for r in rows])


def gravity_wrench(world_sensor, mass, com, world_gravity):
    gravity = world_sensor.inv().apply(world_gravity)
    force = mass * gravity
    return gravity, force, np.cross(com, force)


def reprocess(session, output, model_path, tare_start, tare_end, probe_id, tare_frames=None):
    session = session.resolve()
    output = output.resolve()
    if output == session or session in output.parents:
        raise ValueError('Output must be outside the original session')
    if not 0 <= tare_start < tare_end:
        raise ValueError('Require 0 <= tare-start < tare-end in seconds')
    model = yaml.safe_load(model_path.read_text())
    if model['frame_id'] != 'ft_sensor0_wrench' or model['compensation'] != 'gravity_only':
        raise ValueError('Expected gravity-only model in ft_sensor0_wrench')
    mass = float(model['mass_kg'])
    com = np.asarray(model['com_sensor_m'], dtype=float)
    world = np.asarray(model['world_gravity_mps2'], dtype=float)
    if mass <= 0 or not np.isfinite(mass) or com.shape != (3,) or world.shape != (3,) or not np.isfinite([com, world]).all():
        raise ValueError('Invalid mass, COM or world gravity')
    files = [session/'force_sensor/wrench.csv', session/'force_sensor/force_by_frame.csv',
             session/'mocap/rigid_bodies_raw.csv', session/'calibration/phantom_alignment.yaml']
    hashes = {str(p.relative_to(session)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    wrench = read(files[0])
    frames = read(files[1])
    poses = [r for r in read(files[2]) if r['rigid_body_name'] == probe_id]
    if not wrench or not poses:
        raise ValueError('Missing force or probe poses')
    if any(r['frame_id'] != model['frame_id'] for r in wrench):
        raise ValueError('Wrench CSV frame does not match payload model')
    poses.sort(key=lambda r: int(r['ros_receive_sec'])*10**9+int(r['ros_receive_nanosec']))
    alignment = yaml.safe_load(files[3].read_text())
    cad_to_probe = Rotation.from_euler('xyz', alignment['probe_stl_reference']['rpy_rad'])
    sensor_to_probe = cad_to_probe * Rotation.from_quat(model['probe_cad_to_force_sensor_quaternion_xyzw'])
    normal = cad_to_probe.apply([0, -1, 0])
    t, mt = stamp(wrench), stamp(poses)
    seconds = (t-t[0])*1e-9
    idx = np.searchsorted(mt, t, side='right')-1
    pose_q = vector(poses, 'q', axes='xyzw')
    pose_valid = np.isfinite(pose_q).all(axis=1) & (np.linalg.norm(pose_q, axis=1) > 1e-12)
    pose_q[~pose_valid] = [0, 0, 0, 1]
    valid = (idx >= 0) & (t-mt[np.maximum(idx, 0)] <= 100000000) & pose_valid[np.maximum(idx, 0)]
    world_sensor = Rotation.from_quat(pose_q[np.maximum(idx, 0)]) * sensor_to_probe
    gs, fg, tg = gravity_wrench(world_sensor, mass, com, world)
    rawf, rawt = vector(wrench, 'force_', '_n'), vector(wrench, 'torque_', '_nm')
    valid &= np.isfinite(rawf).all(axis=1) & np.isfinite(rawt).all(axis=1)
    if tare_frames is None:
        tare = valid & (seconds >= tare_start) & (seconds < tare_end)
    else:
        ft = stamp(wrench, 'msg_stamp')
        ft = np.where(ft > 0, ft, t)
        tare = np.zeros(len(wrench), dtype=bool)
        for row in frames:
            if tare_frames[0] <= int(row['frame_index']) <= tare_frames[1]:
                tare |= (ft >= int(row['window_start_ns'])) & (ft <= int(row['window_end_ns']))
        tare &= valid
    if tare.sum() < 10:
        raise ValueError('Not enough valid unloaded samples for tare')
    bf, bt = (rawf-fg)[tare].mean(axis=0), (rawt-tg)[tare].mean(axis=0)
    cf, ct = rawf-fg-bf, rawt-tg-bt
    pf, pt = sensor_to_probe.apply(cf), sensor_to_probe.apply(ct)
    nf = pf @ normal
    tang = np.linalg.norm(pf-nf[:, None]*normal, axis=1)
    rows = []
    for i, old in enumerate(wrench):
        r = dict(old)
        r.update(payload_mass_kg=str(mass), gravity_compensation_valid=str(int(valid[i])),
                 gravity_compensation_status='offline:supplied_payload_CAD' if valid[i] else 'offline:missing_stale_or_invalid_pose_wrench')
        for a, v in zip('xyz', com): r['com_'+a+'_m'] = str(v)
        for a, v in zip('xyzw', sensor_to_probe.as_quat()): r['probe_sensor_q'+a] = str(v)
        for a, v in zip('xyz', normal): r['probe_normal_'+a] = str(v)
        for prefix, values, suffix in [('gravity_', gs[i], '_mps2'), ('gravity_force_', fg[i], '_n'),
                ('gravity_torque_', tg[i], '_nm'), ('bias_force_', bf, '_n'), ('bias_torque_', bt, '_nm'),
                ('contact_force_', cf[i], '_n'), ('contact_torque_', ct[i], '_nm'),
                ('probe_contact_force_', pf[i], '_n'), ('probe_contact_torque_', pt[i], '_nm')]:
            for a, v in zip('xyz', values): r[prefix+a+suffix] = format(v, '.12g') if valid[i] else 'nan'
        r['probe_normal_force_signed_n'] = str(nf[i]) if valid[i] else 'nan'
        r['probe_tangential_force_n'] = str(tang[i]) if valid[i] else 'nan'
        rows.append(r)
    ft = stamp(wrench, 'msg_stamp')
    ft = np.where(ft > 0, ft, t)
    newframes = []
    for old in frames:
        r = dict(old)
        sel = (ft >= int(r['window_start_ns'])) & (ft <= int(r['window_end_ns']))
        if sel.sum() != int(r['sample_count']):
            raise ValueError('Force-window sample count mismatch at frame '+r['frame_index'])
        sel &= valid
        r['contact_sample_count'] = str(int(sel.sum()))
        for prefix, values, suffix in [('contact_force_', cf, '_mean_n'), ('contact_torque_', ct, '_mean_nm'), ('probe_contact_force_', pf, '_mean_n')]:
            for j, a in enumerate('xyz'): r[prefix+a+suffix] = str(values[sel, j].mean()) if sel.any() else ''
        for key, values in [('contact_force_norm_mean_n', np.linalg.norm(cf, axis=1)),
                            ('probe_normal_force_signed_mean_n', nf), ('probe_tangential_force_mean_n', tang)]:
            r[key] = str(values[sel].mean()) if sel.any() else ''
        r['probe_normal_force_signed_std_n'] = str(nf[sel].std()) if sel.any() else ''
        newframes.append(r)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [('wrench.csv', rows), ('force_by_frame.csv', newframes)]:
        with (output/name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    meta = dict(source_session=str(session), model=model, source_sha256=hashes,
                model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                sensor_to_probe_quaternion_xyzw=sensor_to_probe.as_quat().tolist(),
                tare_seconds=[tare_start, tare_end] if tare_frames is None else None,
                tare_frame_indices=tare_frames, tare_samples=int(tare.sum()),
                tare_note='Bias estimated from explicitly selected unloaded recorded interval; original pre-recording tare unavailable.',
                force_bias_N=bf.tolist(), torque_bias_Nm=bt.tolist(), valid_samples=int(valid.sum()),
                compensation='gravity only; no acceleration or angular inertial correction')
    (output/'force_reprocessing.json').write_text(json.dumps(meta, indent=2)+'\n')
    (output/'bota_payload.yaml').write_text(model_path.read_text())
    # Check numerical invariants and that originals were not altered.
    assert np.allclose(cf[tare].mean(axis=0), 0, atol=1e-12)
    assert np.allclose(np.linalg.norm(pf, axis=1), np.linalg.norm(cf, axis=1))
    assert np.allclose(nf**2+tang**2, np.sum(cf**2, axis=1))
    assert all(hashlib.sha256((session/p).read_bytes()).hexdigest() == h for p, h in hashes.items())
    print(f'Wrote {len(rows)} force samples ({valid.sum()} valid), {len(frames)} frame windows to {output}')
    print(f'Tare: {tare.sum()} samples, force bias {bf}, torque bias {bt}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[2]/'ros2_ws/src/clarius_ros2/config/bota_active_payload.yaml')
    parser.add_argument('--tare-start', type=float, required=True)
    parser.add_argument('--tare-end', type=float, required=True)
    parser.add_argument('--probe-id', default='2')
    args = parser.parse_args()
    reprocess(args.session, args.output, args.model, args.tare_start, args.tare_end, args.probe_id)
