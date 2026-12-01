#!/usr/bin/env python3
"""Derive and validate stationary-session hand-eye -> camera mount transforms.

Writes reviewable candidates only. Camera clouds and source calibration stay intact.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pose_matrix(value):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(value['quaternion_xyzw']).as_matrix()
    matrix[:3, 3] = value['translation_m']
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite transform')
    return matrix


def packed(matrix):
    return dict(translation_m=matrix[:3, 3].tolist(),
                quaternion_xyzw=Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist())


def load_poses(path, body):
    records = [r for r in read_rows(path) if r['rigid_body_name'] == str(body)]
    times = np.array([int(r['msg_stamp_sec'])*10**9+int(r['msg_stamp_nanosec']) for r in records], dtype=np.int64)
    translations = np.array([[float(r[k]) for k in 'xyz'] for r in records])
    rotations = Rotation.from_quat([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in records])
    order = np.argsort(times)
    times, unique = np.unique(times[order], return_index=True)
    return times, translations[order][unique], rotations[order][unique]


def interpolate(times, translations, rotations, timestamp):
    j = np.searchsorted(times, timestamp)
    if j == 0 or j == len(times):
        nearest = 0 if j == 0 else len(times)-1
        if abs(int(times[nearest])-timestamp) > 100_000_000:
            raise ValueError('No camera tracking within 100 ms of depth timestamp')
        r, t = rotations[nearest], translations[nearest]
    else:
        if max(timestamp-int(times[j-1]), int(times[j])-timestamp) > 100_000_000:
            raise ValueError('Camera tracking gap at depth timestamp')
        alpha = (timestamp-int(times[j-1]))/int(times[j]-times[j-1])
        r = Slerp([0.,1.], rotations[j-1:j+1])([alpha])[0]
        t = translations[j-1]*(1-alpha)+translations[j]*alpha
    result = np.eye(4); result[:3,:3]=r.as_matrix(); result[:3,3]=t
    return result


def ply_points(path):
    with path.open('rb') as f:
        while True:
            line=f.readline()
            if not line: raise ValueError('Incomplete PLY header')
            if line.strip()==b'end_header':break
        data=np.fromfile(f,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
    return data['xyz'].astype(float)


def derive(session, output, fixed_reference=None):
    session, output = Path(session).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = Path(fixed_reference) if fixed_reference else session/'realsense/optitrack_extrinsics.yaml'
    document = yaml.safe_load(source.read_text())
    factory_path = session/'realsense/factory_calibration.yaml'
    factory = yaml.safe_load(factory_path.read_text())['cameras']
    poses_path = session/'realsense/camera_preview/mocap/rigid_bodies_raw.csv'
    indices = read_rows(session/'realsense/pointclouds/all_frames.csv')
    phantom_times,phantom_positions,phantom_rotations=load_poses(session/'mocap/rigid_bodies_raw.csv','1')
    report = dict(session=str(session), source_calibration_sha256=sha(source), cameras={})
    for model, entry in document['cameras'].items():
        if entry.get('calibration_mode') != 'fixed_world' or entry.get('parent_frame') != 'map':
            raise ValueError(f'{model}: expected saved fixed-world reference calibration')
        times, positions, rotations = load_poses(poses_path, entry['rigid_body_name'])
        if len(times)<100: raise ValueError(f'{model}: too few pose observations')
        # Fit first half; later poses validate the derived constant independently.
        split = len(times)//2
        reference=np.eye(4)
        reference[:3,:3]=rotations[:split].mean().as_matrix()
        reference[:3,3]=positions[:split].mean(0)
        position_error=np.linalg.norm(positions-reference[:3,3],axis=1)*1000
        angle_error=(Rotation.from_matrix(reference[:3,:3]).inv()*rotations).magnitude()*180/np.pi
        if position_error.max()>2 or angle_error.max()>2:
            raise ValueError(f'{model}: reference session is not stationary (2 mm / 2 deg limit)')
        world_depth=pose_matrix(entry['world_T_reference_frame'])
        body_depth=np.linalg.inv(reference)@world_depth
        extrinsics=factory[model]['depth_to_color']
        color_depth=np.eye(4)
        color_depth[:3,:3]=np.array(extrinsics['rotation_column_major']).reshape(3,3,order='F')
        color_depth[:3,3]=extrinsics['translation_m']
        depth_color=np.linalg.inv(color_depth)
        body_color=body_depth@depth_color
        handeye_path=session/'realsense'/entry['source_handeye_file']
        if sha(handeye_path)!=entry['source_handeye_sha256']:
            raise ValueError(f'{model}: hand-eye snapshot checksum mismatch')
        handeye=yaml.safe_load(handeye_path.read_text())['transform']
        expected_color=pose_matrix(dict(translation_m=[handeye['translation'][k] for k in 'xyz'],
                                       quaternion_xyzw=[handeye['rotation'][k] for k in ('x','y','z','w')]))
        if not np.allclose(reference@body_color,expected_color,atol=1e-7):
            raise ValueError(f'{model}: RGB/depth factory chain does not reproduce saved hand-eye pose')
        binding=dict(reference_session=session.name, reference_session_path=str(session),
            method='inverse(mean world_T_body) @ saved world_T_depth',
            training_samples=split, validation_samples=len(times)-split,
            poses_sha256=sha(poses_path), factory_calibration_sha256=sha(factory_path),
            handeye_sha256=entry['source_handeye_sha256'], reference_world_T_body=packed(reference),
            max_position_drift_mm=float(position_error.max()),max_rotation_drift_deg=float(angle_error.max()))
        serial=str(entry['camera_serial']);mountname=f'camera_mount_{serial}.json'
        optical_body=np.linalg.inv(body_depth)
        mount=dict(schema_version=1,camera_serial=serial,convention='camera_optical_T_camera_body',
            camera_body_at_calibration=str(entry['rigid_body_name']),reference_frame=model+'_depth_optical_frame',
            **packed(optical_body), marker_binding=binding,
            rigid_body_T_color_optical_frame=packed(body_color), depth_T_color_optical_frame=packed(depth_color))
        mountpath=output/mountname;mountpath.write_text(json.dumps(mount,indent=2)+'\n')
        new=dict(rigid_body_name=str(entry['rigid_body_name']),camera_serial=serial,
            reference_frame=model+'_depth_optical_frame',calibration_mode='tracked_camera',
            rigid_body_T_reference_frame=packed(body_depth),rigid_body_T_color_optical_frame=packed(body_color),
            depth_T_color_optical_frame=packed(depth_color),source_mount_file=mountname,source_sha256=sha(mountpath),
            source_handeye_file=entry['source_handeye_file'],source_handeye_sha256=entry['source_handeye_sha256'],
            calibration_method='handeye_bound_to_camera_markers',marker_binding=binding,
            transform_chain='world_T_optical(t) = world_T_camera_body(t) @ camera_body_T_optical',
            scope_note='Camera may move; marker mount and OptiTrack rigid-body geometry/origin must remain unchanged.')
        document['cameras'][model]=new
        records=[r for r in indices if r['camera']==model]
        random=np.random.default_rng(20261124)
        selected=random.choice(len(records),min(25,len(records)),replace=False)
        samples=[]
        for i in sorted(selected):
            row=records[i];timestamp=int(row['depth_timestamp_ns'])
            dynamic=interpolate(times,positions,rotations,timestamp)@body_depth
            points=ply_points(session/row['path'])
            delta=points@(dynamic[:3,:3]-world_depth[:3,:3]).T+dynamic[:3,3]-world_depth[:3,3]
            error=np.linalg.norm(delta,axis=1)*1000
            phantom=interpolate(phantom_times,phantom_positions,phantom_rotations,timestamp)[:3,3]
            world_points=points@world_depth[:3,:3].T+world_depth[:3,3]
            near=np.linalg.norm(world_points-phantom,axis=1)<.25
            if near.sum()<100: raise ValueError(f'{model}: not enough points near phantom')
            samples.append(dict(depth_index=int(row['depth_index']),phantom_region_points=int(near.sum()),phantom_region_p95_displacement_mm=float(np.percentile(error[near],95)),
                                median_cloud_displacement_mm=float(np.median(error)),
                                p95_cloud_displacement_mm=float(np.percentile(error,95)),max_cloud_displacement_mm=float(error.max())))
        # This validates preservation of the source calibration, not absolute camera accuracy.
        worst_near=max(s['phantom_region_p95_displacement_mm'] for s in samples)
        print(model, 'maximum near-phantom p95 displacement [mm]:',worst_near,flush=True)
        if worst_near>2:
            raise ValueError(f'{model}: tracked replay differs by >2 mm p95 within 25 cm of phantom')
        report['cameras'][model]=dict(binding=binding,samples=samples,
            median_displacement_mm=float(np.median([s['median_cloud_displacement_mm'] for s in samples])),
            max_p95_displacement_mm=max(s['p95_cloud_displacement_mm'] for s in samples),
            max_phantom_region_p95_displacement_mm=max(s['phantom_region_p95_displacement_mm'] for s in samples))
    document['calibration_mode_note']='Marker-relative optical poses; world poses come only from timestamped camera rigid-body tracking.'
    (output/'optitrack_extrinsics.yaml').write_text(yaml.safe_dump(document,sort_keys=False))
    (output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({m:{k:v for k,v in r.items() if k not in ('binding','samples')} for m,r in report['cameras'].items()},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--fixed-reference',type=Path,help='Original fixed-world YAML when session has already been converted')
    args=parser.parse_args();derive(args.session,args.output,args.fixed_reference)
