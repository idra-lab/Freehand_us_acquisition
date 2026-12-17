"""Build an independent LeRobot trial with native depth and calibration features.

Read-only inputs; only Open-H-required capture clocks are retained; no source paths.
Point clouds remain external and are indexed only on the LeRobot timeline.
"""
import argparse
import copy
import csv
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import io
import json
import shutil
import subprocess
import struct
from pathlib import Path

import clarius_export_metadata as clarius
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
from lerobot.datasets.feature_utils import get_hf_features_from_features
from lerobot.datasets.compute_stats import get_feature_stats


def matrix(t, q):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(q).as_matrix()
    m[:3, 3] = t
    return m


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['cp', '--reflink=auto', str(src), str(dst)], check=True)


def write_world_cloud(src, dst, transform):
    """Save world XYZ only, using lossless low-level compression."""
    with np.load(src, allow_pickle=False) as cloud:
        xyz = cloud['xyz']
        world = (xyz @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
        if not np.isfinite(world).all():
            raise ValueError(f'Nonfinite point cloud: {src}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, array in [('xyz', world)]:
                with archive.open(name+'.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array(stream, array, allow_pickle=False)


def read_camera_tf(acquisition):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage

    # Unchunked MCAP has no message index. Seek over RGB-D payloads rather
    # than reading every image just to retrieve TF. Layout: mcap.dev/spec.
    result = []
    files = sorted((acquisition/'realsense/raw_bag').glob('*.mcap'))
    chunked = False
    for path in files:
        channels = {}
        with path.open('rb') as stream:
            if stream.read(8) != b'\x89MCAP0\r\n':
                raise ValueError(f'Invalid MCAP magic: {path}')
            while True:
                header = stream.read(9)
                if len(header) != 9:
                    raise ValueError(f'Truncated MCAP: {path}')
                opcode, length = struct.unpack('<BQ', header)
                end = stream.tell() + length
                if opcode in (2, 15):
                    break
                if opcode == 6:
                    chunked = True
                    break
                if opcode == 4:
                    channel, _, size = struct.unpack('<HHI', stream.read(8))
                    topic = stream.read(size).decode('utf-8')
                    channels[channel] = topic
                elif opcode == 5:
                    channel = struct.unpack('<H', stream.read(2))[0]
                    if channels[channel] in ('/tf', '/tf_static'):
                        stream.seek(20, 1)
                        data = stream.read(length-22)
                        for tf in deserialize_message(data, TFMessage).transforms:
                            t, q = tf.transform.translation, tf.transform.rotation
                            result.append(dict(parent=tf.header.frame_id, child=tf.child_frame_id,
                                stamp=tf.header.stamp.sec*10**9+tf.header.stamp.nanosec,
                                t=[t.x,t.y,t.z], q=[q.x,q.y,q.z,q.w]))
                stream.seek(end)
        if chunked:
            break
    if files and not chunked:
        return result

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(acquisition/'realsense/raw_bag'), storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_read_order(rosbag2_py.ReadOrder(rosbag2_py.ReadOrderSortBy.File, False))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/tf', '/tf_static']))
    result = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        for tf in deserialize_message(data, TFMessage).transforms:
            t, q = tf.transform.translation, tf.transform.rotation
            result.append(dict(parent=tf.header.frame_id, child=tf.child_frame_id,
                stamp=tf.header.stamp.sec*10**9+tf.header.stamp.nanosec,
                t=[t.x,t.y,t.z], q=[q.x,q.y,q.z,q.w]))
    return result


def build(src, acquisition, dest, tf_path=None, include_pointclouds=True):
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    (dest/'CONVERSION_INCOMPLETE').touch()
    (dest/'meta').mkdir()
    info = json.loads((src/'meta/info.json').read_text())
    old_features = copy.deepcopy(info['features'])
    cameras = [cam for cam in ('d415', 'd435') if f'observation.images.{cam}' in old_features]
    remove = {k for k in old_features if any(x in k for x in (
        '_stamp_ns', 'source_frame_index', 'resampling_offset_ms',
        '_color_index', '_depth_index', '_pointcloud_index', 'session_id', 'operator_id'))}
    # Open-H requires the reference acquisition clock and per-stream camera clocks.
    capture_clocks = {'observation.meta.host_stamp_ns'} | {
        f'observation.meta.{cam}_{kind}_stamp_ns'
        for cam in ('d415', 'd435') for kind in ('color', 'depth')}
    remove -= capture_clocks
    if not include_pointclouds:
        remove.update(k for k in old_features if '_pointcloud_' in k)
    features = {k:copy.deepcopy(v) for k,v in old_features.items() if k not in remove}
    for key in ('action', 'observation.state'):
        features[key]['info'] = dict(frame='optitrack_world', body_frame='probe_rigid_body',
            position_unit='m', quaternion_order='xyzw', gripper_value=0,
            semantics='Probe pose of the next exported row in the same episode' if key == 'action' else 'Measured probe pose')
    features['observation.images.ultrasound'].setdefault('info', {})['frame'] = 'us_image_center'
    for v in features.values():
        v['shape'] = tuple(v['shape'])
    originals = [json.loads(l) for l in (src/'meta/frame_provenance.jsonl').open()]
    assert len(originals) == info['total_frames']
    assert all(c['depth_scale_m'] == 0.001 for row in originals for c in row['cameras'].values()), 'PNG depth input must be in millimetres'
    with (acquisition/'clarius/processed/frame_metadata.csv').open() as stream:
        us_frames = {int(r['frame_index']):r for r in csv.DictReader(stream)}
    cal = yaml.safe_load((acquisition/'calibration/transforms.yaml').read_text())
    factory = yaml.safe_load((acquisition/'realsense/factory_calibration.yaml').read_text())['cameras'] if cameras else {}
    extr = yaml.safe_load((acquisition/'realsense/optitrack_extrinsics.yaml').read_text())['cameras'] if cameras else {}
    uscal = json.loads((acquisition/'calibration/probe_image_plane_calibration.json').read_text())
    us_matrix = np.array(uscal['matrix']); us_matrix[:3, 3] /= 1000
    session_file = acquisition/'session.json'
    session_metadata = json.loads(session_file.read_text()) if session_file.exists() else {}
    constants = clarius.probe_values(session_metadata)
    features.update(clarius.extra_features(constants))
    def numeric(key, values, description, **details):
        a = np.asarray(values, dtype=np.float32).reshape(-1)
        constants[key] = a.tolist()
        features[key] = dict(dtype='float32',shape=(len(a),),names=None,
                             info=dict(description=description, **details))
    def transform(key, m, parent, child, **details):
        numeric(key, m, 'Row-major 4x4; column vectors: p_parent = T @ p_child',
                parent_frame=parent, child_frame=child, translation_unit='m', **details)
    transform('observation.meta.probe_from_us_image',us_matrix,'probe_rigid_body','us_image_center',
              calibration_status=uscal['status'])
    rot = cal['bota_mocap_orientation']
    sensor_to_probe = Rotation.from_euler('xyz',rot['probe_cad_to_rigid_body_rpy_rad'])*Rotation.from_quat(rot['probe_cad_to_force_sensor_quaternion_xyzw'])
    numeric('observation.meta.probe_from_force_rotation',sensor_to_probe.as_matrix(),
            'Row-major 3x3; rotates sensor vectors into probe axes; torque origin remains at force sensor',
            parent_frame='probe_rigid_body',child_frame='ft_sensor0_wrench')
    features['observation.meta.imu']['info'] = dict(frame='clarius_imu',orientation_reference='native Clarius magnetic/gravity reference',
        gyroscope_units='rad/s',acceleration_units='g including gravity',magnetometer_units='native unconfirmed',
        optitrack_alignment_available=False,quaternion_order='xyzw')
    force_keys = ['observation.meta.force_torque','observation.meta.contact_force_torque']
    for key in force_keys:
        features[key+'_sensor'] = copy.deepcopy(features[key])
        features[key+'_sensor']['info'] = dict(frame='ft_sensor0_wrench',force_unit='N',torque_unit='N m',torque_origin='force sensor')
        features[key]['info'] = dict(frame='optitrack_world',force_unit='N',torque_unit='N m',torque_origin='force sensor',processing='Rotation only; existing compensation unchanged')
    features['observation.meta.world_from_force_rotation'] = dict(dtype='float32',shape=(9,),names=None,
        info=dict(parent_frame='optitrack_world',child_frame='ft_sensor0_wrench',convention='Row-major rotation; world vector = R @ sensor vector; no torque origin shift'))
    features['observation.meta.us_depth_mm'] = dict(dtype='float32',shape=(1,),names=['depth_mm'],
        info=dict(units='mm',description='Displayed US axial extent: image height times recorded pixel spacing; not RealSense depth'))
    for cam in cameras:
        features[f'observation.images.{cam}'].setdefault('info', {})['frame']=f'{cam}_color_optical_frame'
        for kind in ['color','depth']:
            c=factory[cam][kind]
            numeric(f'observation.meta.{cam}_{kind}_intrinsics',c['K'],'Row-major camera intrinsic matrix; pixels',frame=c['frame_id'])
            numeric(f'observation.meta.{cam}_{kind}_distortion',c['D'],'Camera distortion coefficients',model=c['distortion_model'])
        for field, suffix, parent, child in [
            ('rigid_body_T_reference_frame','body_from_depth','camera_body',f'{cam}_depth_optical_frame'),
            ('rigid_body_T_color_optical_frame','body_from_color','camera_body',f'{cam}_color_optical_frame'),
            ('depth_T_color_optical_frame','depth_from_color',f'{cam}_depth_optical_frame',f'{cam}_color_optical_frame')]:
            c=extr[cam][field]
            transform(f'observation.meta.{cam}_{suffix}',matrix(c['translation_m'],c['quaternion_xyzw']),f'{cam}_{parent}' if parent=='camera_body' else parent,child)
        features[f'observation.images.{cam}_depth']=dict(dtype='image',shape=(factory[cam]['depth']['height'],factory[cam]['depth']['width'],1),names=['height','width','channel'],
            info=dict(is_depth_map=True,depth_unit='mm',frame=f'{cam}_depth_optical_frame',invalid_pixel_value=0))
    # Dynamic camera poses from recorded TF, interpolated at the associated image times.
    tf=(json.loads(tf_path.read_text()) if tf_path else read_camera_tf(acquisition)) if cameras else []
    print('TF edges:',sorted(set((x['parent'],x['child']) for x in tf)),flush=True)
    series={}
    for cam in cameras:
        # Recorder publishes world -> camera_link. Factory TF supplies link -> optical.
        for child in sorted(set(x['child'] for x in tf if cam in x['child'])):
            seq=[x for x in tf if x['child']==child and x['parent'] in ['map','optitrack_world','world']]
            if seq: series[cam]=(child,seq);break
        if cam not in series: raise ValueError(f'No world camera transform for {cam}')
    dynamic={}
    def dynamic_transform(key,parent,child):
        features[key]=dict(dtype='float32',shape=(16,),names=None,info=dict(parent_frame=parent,child_frame=child,
            convention='Row-major 4x4; column vectors: p_parent = T @ p_child',translation_unit='m'))
        dynamic[key]=[]
    dynamic_transform('observation.meta.world_from_probe','optitrack_world','probe_rigid_body')
    dynamic_transform('observation.meta.world_from_us_image','optitrack_world','us_image_center')
    for cam,(child,seq) in series.items():
        unique={x['stamp']:x for x in seq}; times=np.array(sorted(unique),dtype=np.int64); seq=[unique[int(t)] for t in times]
        series[cam]=(child,times,np.array([x['t'] for x in seq]),Rotation.from_quat([x['q'] for x in seq]))
        for kind in ['color','depth']:
            dynamic_transform(f'observation.meta.world_from_{cam}_{kind}','optitrack_world',f'{cam}_{kind}_optical_frame')
            features[f'observation.meta.{cam}_{kind}_pose_valid']=dict(dtype='int64',shape=(1,),names=['valid'])
    tf=list({(x['parent'],x['child']): x for x in tf}.values())
    schema=get_hf_features_from_features(features).arrow_schema
    info['features']=features
    stats={k:v for k,v in json.loads((src/'meta/stats.json').read_text()).items() if k in features}
    values={k:[] for k in features if (k not in old_features or k in force_keys or k.endswith('_pointcloud_valid')) and features[k]['dtype'] not in ['image','video']}
    depth_samples={cam:[] for cam in cameras}
    depth_sample_episodes={cam:[] for cam in cameras}
    blank={}
    for cam in cameras:
        buffer=io.BytesIO()
        Image.fromarray(np.zeros((factory[cam]['depth']['height'],factory[cam]['depth']['width']),dtype=np.uint16)).save(buffer,format='PNG')
        blank[cam]=buffer.getvalue()
    cloud_map={};cloud_entries=[];cloud_records=[];pos=0
    cloud_workers=ThreadPoolExecutor(max_workers=3)
    cloud_pending=deque()
    for input_file in sorted((src/'data').rglob('*.parquet')):
        target=dest/input_file.relative_to(src);target.parent.mkdir(parents=True,exist_ok=True)
        with pq.ParquetWriter(target,schema,compression='snappy') as writer:
            for batch in pq.ParquetFile(input_file).iter_batches(batch_size=16):
                output=[]
                for row in batch.to_pylist():
                    original=originals[pos]
                    out={k:v for k,v in row.items() if k in features}
                    for key, value in out.items():
                        if isinstance(value, dict) and 'bytes' in value:
                            value['path'] = None
                    out.update(constants)
                    state=row['observation.state'];wp=matrix(state[:3],state[3:7])
                    world_force = wp[:3,:3] @ sensor_to_probe.as_matrix()
                    out['observation.meta.world_from_force_rotation'] = world_force.reshape(-1).tolist()
                    for key in force_keys:
                        measured = np.asarray(row[key], dtype=np.float64)
                        out[key+'_sensor'] = measured.tolist()
                        out[key] = np.r_[world_force @ measured[:3], world_force @ measured[3:]].tolist()
                    us = us_frames[original['source_frame_index']]
                    for name, column in clarius.DIMENSIONS.items():
                        out[clarius.PREFIX + name] = int(us[column])
                    out['observation.meta.us_depth_mm'] = float(us['height'])*float(us['microns_per_pixel'])/1000
                    out['observation.meta.world_from_probe']=wp.reshape(-1).tolist()
                    out['observation.meta.world_from_us_image']=(wp@us_matrix).reshape(-1).tolist()
                    record=dict(episode_index=row['episode_index'],frame_index=row['frame_index'],timestamp=row['timestamp'],cameras={})
                    for cam in cameras:
                        c=original['cameras'][cam]
                        data=(src/c['depth_path']).read_bytes() if c['depth_valid'] else blank[cam]
                        out[f'observation.images.{cam}_depth']={'bytes':data,'path':None}
                        if pos%8==0 or row['frame_index']==0:
                            a=np.asarray(Image.open(io.BytesIO(data)),dtype=np.float32)
                            depth_samples[cam].append(a[::16,::16][None,:,:])
                            depth_sample_episodes[cam].append(row['episode_index'])
                        for kind in ['color','depth']:
                            child,times,translations,rotations=series[cam]
                            stamp=c[f'{kind}_stamp_ns'];ix=np.searchsorted(times,stamp)
                            valid=bool(c[f'{kind}_valid'] and 0<ix<len(times) and stamp-times[ix-1]<=50_000_000 and times[ix]-stamp<=50_000_000)
                            result=np.zeros((4,4))
                            if valid:
                                a,b=int(times[ix-1]),int(times[ix]);alpha=(stamp-a)/(b-a)
                                q=Slerp([0.,1.],rotations[ix-1:ix+1])([alpha])[0].as_quat()
                                world_link=matrix((1-alpha)*translations[ix-1]+alpha*translations[ix],q)
                                optical=f'{cam}_{kind}_optical_frame'
                                edges=[x for x in tf if x['parent']==child and x['child']==optical]
                                if edges: link_opt=matrix(edges[0]['t'],edges[0]['q'])
                                elif child==optical:link_opt=np.eye(4)
                                else:
                                    # Factory tf is usually link -> stream frame -> optical frame.
                                    found=False
                                    for e in tf:
                                        if e['parent']!=child:continue
                                        e2=next((z for z in tf if z['parent']==e['child'] and z['child']==optical),None)
                                        if e2:
                                            link_opt=matrix(e['t'],e['q'])@matrix(e2['t'],e2['q']);found=True;break
                                    if not found: raise ValueError((child,optical,'missing static chain'))
                                result=world_link@link_opt
                            out[f'observation.meta.world_from_{cam}_{kind}']=result.reshape(-1).tolist()
                            out[f'observation.meta.{cam}_{kind}_pose_valid']=int(valid)
                        cloud=c.get('pointcloud') if include_pointclouds else None
                        cloud_valid=bool(cloud and out[f'observation.meta.{cam}_depth_pose_valid'])
                        if include_pointclouds:out[f'observation.meta.{cam}_pointcloud_valid']=int(cloud_valid)
                        if cloud_valid:
                            key=cloud['path']
                            if key not in cloud_map:
                                n=len(cloud_map);rel=f'pointclouds/{cam}/cloud_{n:06d}.npz'
                                pose=np.array(out[f'observation.meta.world_from_{cam}_depth']).reshape(4,4)
                                cloud_pending.append(cloud_workers.submit(write_world_cloud,src/key,dest/rel,pose))
                                if len(cloud_pending)>=6:cloud_pending.popleft().result()
                                cloud_map[key]=rel
                                cloud_entries.append(dict(path=rel,frame='optitrack_world',units='m'))
                            record['cameras'][cam]=cloud_map[key]
                        else:record['cameras'][cam]=None
                    for k in values:values[k].append(out[k])
                    # Video features are resolved through episode metadata, not Parquet columns.
                    output.append({k:v for k,v in out.items() if k in schema.names})
                    cloud_records.append(record);pos+=1
                writer.write_table(pa.Table.from_pylist(output,schema=schema))
                if pos%160==0:print('frames',pos,flush=True)
    for pending in cloud_pending:pending.result()
    cloud_workers.shutdown(wait=True)
    for k,v in values.items():
        a=np.asarray(v);a=a.reshape(len(a),-1)
        stats[k]={n:x.tolist() for n,x in get_feature_stats(a,axis=0,keepdims=False).items()}
    for cam,samples in depth_samples.items():
        st=get_feature_stats(np.array(samples),axis=(0,2,3),keepdims=True)
        st={k:(v if k=='count' else v.squeeze(0)) for k,v in st.items()}
        stats[f'observation.images.{cam}_depth']={k:v.tolist() for k,v in st.items()}
    episode_ids=np.array([r['episode_index'] for r in cloud_records])
    for p in sorted((src/'meta/episodes').rglob('*.parquet')):
        rows=[]
        for original_row in pq.read_table(p).to_pylist():
            episode=original_row['episode_index']
            row={k:v for k,v in original_row.items() if not k.startswith('stats/') or any(k.startswith('stats/'+f+'/') for f in features)}
            mask=episode_ids==episode
            for key,value in values.items():
                array=np.asarray(value).reshape(len(value),-1)[mask]
                for name,value in get_feature_stats(array,axis=0,keepdims=False).items():
                    row[f'stats/{key}/{name}']=value.tolist()
            for cam,samples in depth_samples.items():
                array=np.array(samples)[np.array(depth_sample_episodes[cam])==episode]
                st=get_feature_stats(array,axis=(0,2,3),keepdims=True)
                for name,value in st.items():
                    row[f'stats/observation.images.{cam}_depth/{name}']=(value if name=='count' else value.squeeze(0)).tolist()
            rows.append(row)
        target=dest/p.relative_to(src);target.parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows),target)
    for k,feature in features.items():
        if feature['dtype']=='video':
            # Read the standard episode locations; copy to keep the trial independent.
            for p in (src/'videos'/k).rglob('*.mp4'):copy_file(p,dest/p.relative_to(src))
    shutil.copy2(src/'meta/tasks.parquet',dest/'meta/tasks.parquet')
    shutil.copy2(src/'meta/README.md',dest/'meta/README.md')
    for annotation in src.rglob('*'):
        if annotation.is_file() and ('annot' in annotation.name.lower() or 'label' in annotation.name.lower()):
            target=dest/annotation.relative_to(src);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(annotation,target)
            assert annotation.read_bytes()==target.read_bytes()
    intrinsics = {}
    for cam in cameras:
        for kind in ('color', 'depth'):
            c = factory[cam][kind]
            key = f'observation.images.{cam}' + ('_depth' if kind == 'depth' else '')
            intrinsics[key] = dict(model='pinhole', width=c['width'], height=c['height'],
                fx=c['K'][0], fy=c['K'][4], cx=c['K'][2], cy=c['K'][5],
                distortion_model='opencv_radtan' if c['distortion_model'] == 'plumb_bob' else c['distortion_model'],
                distortion_coeffs=c['D'])
    (dest/'meta/calibration').mkdir(exist_ok=True)
    (dest/'meta/calibration/camera_intrinsics.json').write_text(json.dumps(intrinsics, indent=2)+'\n')
    info['clarius_imaging_parameters'] = clarius.describe(features, stats)
    (dest/'meta/info.json').write_text(json.dumps(info,indent=2)+'\n')
    (dest/'meta/stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    if include_pointclouds:
        (dest/'pointclouds').mkdir(exist_ok=True)
        (dest/'pointclouds/index.json').write_text(json.dumps(dict(convention='Rows use the LeRobot episode_index, frame_index and timestamp; XYZ in OptiTrack world, metres; XYZ only, no RGB; null when camera pose or cloud is invalid',frames=cloud_records),indent=2)+'\n')
    shutil.copy2(Path(__file__).with_name('pointcloud_reconstruction.md'),dest/'POINTCLOUDS.md')
    shutil.copy2(Path(__file__).with_name('generate_pointclouds.py'),dest/'generate_pointclouds.py')
    (dest/'CONVERSION_INCOMPLETE').unlink()
    print('COMPLETE',dest,pos,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('acquisition',type=Path);p.add_argument('output',type=Path);p.add_argument('--tf-json',type=Path,help='Optional external cache of recorded TF; never copied into the dataset')
    a=p.parse_args();build(a.dataset,a.acquisition,a.output,a.tf_json)
