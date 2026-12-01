#!/usr/bin/env python3
"""Bind saved IR results using fresh camera poses, with unchanged-placement confirmation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'handeye_jazzy_ws/src/optitrack_handeye'))
from optitrack_handeye.auto_binding import CameraBinding
from optitrack_handeye.ir_binding import verify_depth_ir_geometry, make_ir_mount, save_ir_mount


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-unchanged-placement', action='store_true', required=True,
        help='Confirm cameras and OptiTrack origin have not moved since the saved IR calibrations')
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--timeout', type=float, default=45)
    parser.add_argument('--topic', default='/rigid_bodies')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from mocap4r2_msgs.msg import RigidBodies
    active = yaml.safe_load((ROOT/'calibration/realsense_optitrack_extrinsics.yaml').read_text())
    mapping = json.loads((ROOT/'calibration/cameras/optitrack_camera_mapping.json').read_text())
    captures = {}
    for model in ('d415','d435'):
        serial = str(active['cameras'][model]['camera_serial'])
        source = Path.home()/'.ros2/easy_handeye2/calibrations'/(model+'_optitrack_probe2_ir.calib')
        captures[model] = dict(serial=serial, body=str(mapping[model]), source=source,
            raw=source.read_bytes(), geometry=verify_depth_ir_geometry(serial), samples=[], seen=set(), last=0.)
    rclpy.init()
    node = rclpy.create_node('bind_saved_ir_camera_markers')
    def receive(msg):
        stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec
        if msg.header.frame_id!='map' or stamp<=0: return
        for model,c in captures.items():
            if len(c['samples'])>=200 or stamp in c['seen']: continue
            bodies=[b for b in msg.rigidbodies if b.rigid_body_name==c['body']]
            if len(bodies)!=1: continue
            b=bodies[0]; p=b.pose.position; q=b.pose.orientation
            t=[p.x,p.y,p.z]; rotation=[q.x,q.y,q.z,q.w]
            if not np.isfinite(t+rotation).all() or abs(np.linalg.norm(rotation)-1)>.01: continue
            now=time.monotonic()
            if c['last'] and now-c['last']>1:
                c['samples'].clear(); c['seen'].clear()
            c['last']=now; c['seen'].add(stamp)
            c['samples'].append(dict(timestamp_ns=stamp, translation_m=t, quaternion_xyzw=rotation))
            if len(c['samples'])%50==0: print(f"{model} body {c['body']}: {len(c['samples'])}/200 poses",flush=True)
    sub=node.create_subscription(RigidBodies,args.topic,receive,qos_profile_sensor_data)
    deadline=time.monotonic()+args.timeout
    try:
        while time.monotonic()<deadline and not all(len(c['samples'])==200 for c in captures.values()):
            rclpy.spin_once(node,timeout_sec=.2)
    finally:
        node.destroy_node(); rclpy.shutdown()
    candidates={}
    for model,c in captures.items():
        if len(c['samples'])!=200 or time.monotonic()-c['last']>2:
            raise RuntimeError(f"{model}: need 200 fresh poses; got {len(c['samples'])}")
        helper=CameraBinding.__new__(CameraBinding); helper.body=c['body']
        helper.samples=[(np.asarray(s['translation_m']),np.asarray(s['quaternion_xyzw'])/np.linalg.norm(s['quaternion_xyzw'])) for s in c['samples']]
        reference,inliers=helper.reference_pose()
        evidence=dict(method='robust mean of 200 fresh unique OptiTrack poses for saved IR calibration',
            samples=200,inlier_samples=inliers,rejected_samples=200-inliers,
            user_confirmation='Both cameras and OptiTrack origin unchanged since latest IR calibrations',
            factory_depth_to_infra1_identity_verified=True,factory_depth_to_infra1=c['geometry'])
        mount=make_ir_mount(model,c['serial'],c['body'],c['raw'],reference,evidence)
        if c['source'].read_bytes()!=c['raw']: raise RuntimeError('IR calibration changed while collecting')
        candidates[model]=mount
    args.output.mkdir(parents=True,exist_ok=True)
    for model,mount in candidates.items():
        c=captures[model]
        (args.output/(model+'_mount.json')).write_text(json.dumps(mount,indent=2)+'\n')
        (args.output/(model+'_poses.json')).write_text(json.dumps(c['samples'],indent=2)+'\n')
        (args.output/mount['source_handeye_file']).write_bytes(c['raw'])
        if args.apply:
            path=save_ir_mount(ROOT,mount,c['raw'],c['samples'])
            print(f'Applied {model} IR -> body {c["body"]}: {path}',flush=True)
        else: print(f'Validated {model} IR mount candidate',flush=True)

if __name__=='__main__': main()
