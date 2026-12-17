"""Geometry, resampling and real writer integration tests with synthetic sensor data."""
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from session_to_lerobot import action, matrix, timeline, action_is_valid, parse_operator_id


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)


class Geometry(unittest.TestCase):
    def test_operator_id_numeric_labels(self):
        for value, expected in [('004', 4), ('000', 0), (7, 7), (None, None), (str(2**63-1), 2**63-1)]:
            self.assertEqual(parse_operator_id(value), expected)
        for value in [True, -1, 4.0, '', 'operator_004', '4.5', '-1', str(2**63)]:
            with self.assertRaises(ValueError):
                parse_operator_id(value)


    def test_failed_camera_capture_cannot_be_exported(self):
        from types import SimpleNamespace
        from session_to_lerobot import convert
        with tempfile.TemporaryDirectory() as tmp:
            session=Path(tmp)
            (session/'CAMERA_CAPTURE_FAILED').write_text('stream downgraded')
            with self.assertRaisesRegex(ValueError,'failed camera capture'):
                convert(SimpleNamespace(session=session))

    def test_final_validation_failure_keeps_output_unpublished(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from session_to_lerobot import convert
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);session=root/'session';session.mkdir()
            for name in ('calibration/transforms.yaml','calibration/probe_image_plane_calibration.json','calibration/phantom_alignment.yaml','calibration/imu_frames.json','clarius/processed/frame_metadata.csv'):
                p=session/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixture')
            dest=root/'final'
            args=SimpleNamespace(session=session,output=dest,inspect=False,pointclouds="off")
            def build(source,session,ready,**kwargs):ready.mkdir()
            with patch('session_to_lerobot._convert_recorded'), patch('imu_features.configuration'), patch('build_native_trial.build',side_effect=build), patch('split_imu_features.split'), patch('session_to_lerobot.subprocess.run',side_effect=subprocess.CalledProcessError(1,'validator')):
                with self.assertRaises(subprocess.CalledProcessError):convert(args)
            self.assertFalse(dest.exists())
            self.assertTrue(list(root.glob('.final-conversion-*')))
            dest.mkdir();annotation=dest/'lerobot_annotations.json';annotation.write_text('must remain')
            with self.assertRaisesRegex(ValueError,'never overwritten'):convert(args)
            self.assertEqual(annotation.read_text(),'must remain')

    def test_local_action(self):
        q=Rotation.from_euler('z',90,degrees=True).as_quat()
        a=np.r_[0,0,0,q]; b=np.r_[0,0.01,0,q]
        np.testing.assert_allclose(action(a,b),[0.01,0,0,0,0,0],atol=1e-7)

    def test_one_episode_and_no_silent_time_compression(self):
        rows=[{'index':i,'stamp':10**18+t} for i,t in [(0,0),(1,50_000_000),(3,100_000_000),(4,150_000_000)]]
        episodes=timeline(rows,20,25)
        self.assertEqual([[r['index'] for r,t in e] for e in episodes],[[0,1,3,4]])
        self.assertEqual([action_is_valid(episodes[0],i,20) for i in range(4)],
                         [True,True,True,False])
        split = timeline(rows + [{'index':5,'stamp':10**18+1_000_000_000}],20,25)
        self.assertEqual(len(split), 2)
        self.assertFalse(action_is_valid(split[0], len(split[0])-1, 20))
        self.assertEqual(split[1][-1][0]['index'], 5)
        self.assertEqual(timeline([],20,25),[])
        self.assertEqual(len(timeline(rows[:1],20,25)[0]),1)

    def test_short_gap_uses_nearest_bundle_with_bounded_offset(self):
        rows=[{'index':i,'stamp':10**18+t} for i,t in [(0,0),(1,150_000_000),(2,200_000_000)]]
        ep=timeline(rows,20,25,100)[0]
        self.assertEqual([r['index'] for r,t in ep],[0,0,1,1,2])
        self.assertEqual([r['gap_filled'] for r,t in ep],[False,True,True,False,False])
        np.testing.assert_array_equal(np.diff([t for r,t in ep]),50_000_000)
        self.assertEqual([action_is_valid(ep,i,20) for i in range(5)], [True,True,True,True,False])
        self.assertNotIn('gap_filled',rows[0])
        self.assertEqual(len(timeline(rows,20,25,0)), 2)
        split = timeline([rows[0],{'index':1,'stamp':10**18+300_000_000}],20,25,100)
        self.assertEqual(len(split), 2)
        for episode in split:
            self.assertTrue(all(abs(r['stamp']-t) <= 100_000_000 for r,t in episode))
            self.assertFalse(action_is_valid(episode, len(episode)-1, 20))

    def test_full_export_rgb_depth_force(self):
        import yaml
        import rosbag2_py
        from rclpy.serialization import serialize_message
        from sensor_msgs.msg import Image as RosImage
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); session=root/'session'; session.mkdir()
            recorded_cli=root/'recorded_cli.py'
            recorded_cli.write_text('import sys\nsys.path.insert(0, '+repr(str(Path(__file__).parent))+')\nimport session_to_lerobot as m\nm.convert=m._convert_recorded\nif "--pointclouds" not in sys.argv: sys.argv.extend(["--pointclouds","auto"])\nm.main()\n')
            (session/'session.json').write_text(json.dumps({'session_id':'20261125_141942_189','operator_id':'007','task_description':'Synthetic test','imaging_parameters':{'probe_info_from_sdk':{'elements':192,'center_frequency_raw':10},'declared_by_operator':{'imaging_frequency_mhz':10}},'note':'synthetic integration fixture, not acquired data'}))
            frames=[]; poses=[]; forces=[]; imus=[]; assocs=[]
            bag=session/'realsense/raw_bag'; bag.parent.mkdir(parents=True)
            writer=rosbag2_py.SequentialWriter()
            writer.open(rosbag2_py.StorageOptions(uri=str(bag),storage_id='mcap'),rosbag2_py.ConverterOptions('cdr','cdr'))
            topics={'color':'/realsense/d415/color/image_raw','depth':'/realsense/d415/depth/image_rect_raw'}
            for idx,t in enumerate(topics.values()): writer.create_topic(rosbag2_py.TopicMetadata(id=idx,name=t,type='sensor_msgs/msg/Image',serialization_format='cdr'))
            for i in range(5):
                ns=1794407436000000000+i*50_000_000
                rel=f'clarius/processed/frame_{i:08d}.pgm'; p=session/rel; p.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(np.random.default_rng(i).integers(0,256,(32,48),dtype=np.uint8)).save(p)
                frames.append(dict(frame_index=i,path=rel,ros_stamp_sec=ns//10**9,ros_stamp_nanosec=ns%10**9,clarius_timestamp_ns=i*50_000_000,width=48,height=32,encoding='mono8',dataset_valid=1,pixel_spacing_mm=0.1,microns_per_pixel=100,speed_of_sound_m_s=1490 if i else 0))
                poses.append(dict(frame_index=i,role='probe',rigid_body_name='2',pose_valid=1,frame_synchronized_timestamp_ns=ns,x=i*0.001,y=0,z=0,qx=0,qy=0,qz=0,qw=1))
                force=dict(frame_index=i,sample_count=2,contact_sample_count=2,
                           contact_force_norm_mean_n=[2.0,1.5,2.0,float('nan'),2.0][i])
                for a in 'xyz':
                    force[f'force_{a}_mean_n']=1; force[f'torque_{a}_mean_nm']=2
                    force[f'contact_force_{a}_mean_n']=3; force[f'contact_torque_{a}_mean_nm']=4
                forces.append(force)
                imus.append(dict(frame_index=i,imu_valid=1,**{k:0 for k in ['gx','gy','gz','ax','ay','az','mx','my','mz','qx','qy','qz']},qw=1))
                imus[-1].update(gx=1.,ax=2.,mx=3.)
                assoc=dict(frame_index=i)
                for kind,topic in topics.items():
                    arr=np.full((32,48,3),i*20,dtype=np.uint8) if kind=='color' else np.full((32,48),1000+i,dtype=np.uint16)
                    msg=RosImage(); msg.height=32; msg.width=48; msg.encoding='rgb8' if kind=='color' else '16UC1'; msg.step=48*(3 if kind=='color' else 2); msg.data=arr.tobytes(); msg.header.stamp.sec=ns//10**9; msg.header.stamp.nanosec=ns%10**9
                    writer.write(topic,serialize_message(msg),ns)
                    assoc.update({f'd415_{kind}_association_valid':1,f'd415_{kind}_index':i,f'd415_{kind}_timestamp_ns':ns})
                assocs.append(assoc)
            from tf2_msgs.msg import TFMessage
            from geometry_msgs.msg import TransformStamped
            writer.create_topic(rosbag2_py.TopicMetadata(id=10,name='/tf',type='tf2_msgs/msg/TFMessage',serialization_format='cdr'))
            for i in range(-1,6):
                ns=1794407436000000000+i*50_000_000
                msg=TFMessage()
                for parent,child,t in [('map','d415_link',[1.,2.,3.]),('d415_link','d415_color_optical_frame',[0.,0.,0.]),('d415_link','d415_depth_optical_frame',[0.,0.,0.])]:
                    tf=TransformStamped();tf.header.frame_id=parent;tf.child_frame_id=child
                    tf.header.stamp.sec=ns//10**9;tf.header.stamp.nanosec=ns%10**9
                    tf.transform.translation.x,tf.transform.translation.y,tf.transform.translation.z=t
                    tf.transform.rotation.w=1.;msg.transforms.append(tf)
                writer.write('/tf',serialize_message(msg),ns)
            del writer
            ci=dict(width=48,height=32,K=[40,0,24,0,40,16,0,0,1],D=[0]*5,distortion_model='plumb_bob')
            (session/'realsense/factory_calibration.yaml').write_text(yaml.safe_dump(dict(cameras={'d415':{'color':ci,'depth':ci,'depth_to_color':{'rotation_column_major':np.eye(3).flatten().tolist(),'translation_m':[0,0,0]}}})))
            extrinsics={'cameras': {'d415': {'translation_m': [1,2,3]}}}
            (session/'realsense/optitrack_extrinsics.yaml').write_text(yaml.safe_dump(extrinsics))
            (session/'calibration').mkdir()
            (session/'calibration/probe_image_plane_calibration.json').write_text(json.dumps({'source_frame':'image_center','target_frame':'optitrack_rigid_body','translation_unit':'mm','matrix':np.eye(4).tolist()}))
            (session/'calibration/imu_frames.json').write_text(json.dumps({'imu_frame':'imu'}))
            (session/'force_sensor').mkdir()
            (session/'force_sensor/recording_tare.yaml').write_text('bias: [1, 2, 3]\n')
            write_csv(session/'clarius/processed/frame_metadata.csv',frames)
            write_csv(session/'mocap/rigid_bodies_by_frame.csv',poses)
            write_csv(session/'force_sensor/force_by_frame.csv',forces)
            write_csv(session/'imu/imu_by_frame.csv',imus)
            write_csv(session/'synchronization/realsense_by_frame.csv',assocs)
            cloud_dir=session/'realsense/pointclouds/d415';cloud_dir.mkdir(parents=True)
            np.savez_compressed(cloud_dir/'frame0.npz',xyz=np.array([[.1,.2,1]],dtype=np.float32),rgb=np.array([[1,2,3]],dtype=np.uint8))
            write_csv(session/'synchronization/pointcloud_by_frame.csv',[dict(frame_index=0,camera='d415',depth_index=0,color_index=0,pointcloud_valid=1,path='realsense/pointclouds/d415/frame0.npz',point_count=1,frame_id='')])
            cal=root/'plane.json'; t=np.eye(4); t[2,3]=0.02
            cal.write_text(json.dumps(dict(units='m',rigid_body_name='2',rigid_body_T_image=t.tolist())))
            out=root/'export'
            subprocess.run([sys.executable,str(recorded_cli),str(session),'--output',str(out),'--fps','20','--image-plane-calibration',str(cal),'--cameras','required'],check=True)
            subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'third_party/open-h-embodiment/scripts/validation/validate_formatting.py'),str(out)],check=True, env={**os.environ, 'HF_DATASETS_CACHE':str(root/'hf_cache')})
            data=pq.read_table(next((out/'data').rglob('*.parquet'))).to_pydict()
            info=json.loads((out/'meta/info.json').read_text())
            self.assertEqual(info['total_episodes'],1)
            self.assertEqual(set(data['episode_index']),{0})
            self.assertEqual(info['features']['observation.images.ultrasound']['dtype'],'image')
            self.assertEqual(info['features']['observation.images.ultrasound_video']['dtype'],'video')
            self.assertEqual(info['features']['observation.images.d415']['dtype'],'video')
            self.assertEqual(data['observation.meta.probe_type'], ['unknown'] * 5)
            self.assertEqual(data['observation.meta.session_id'], ['20261125_141942_189'] * 5)
            self.assertEqual(data['observation.meta.operator_id'], [7] * 5)
            import av
            ep_meta = pq.read_table(next((out/'meta/episodes').rglob('*.parquet'))).to_pylist()[0]
            key = 'observation.images.ultrasound_video'
            video_path = out/info['video_path'].format(video_key=key,
                chunk_index=ep_meta[f'videos/{key}/chunk_index'],
                file_index=ep_meta[f'videos/{key}/file_index'])
            self.assertEqual(ep_meta[f'videos/{key}/from_timestamp'], 0)
            self.assertAlmostEqual(ep_meta[f'videos/{key}/to_timestamp'], len(data['timestamp'])/info['fps'])
            with av.open(str(video_path)) as video:
                self.assertEqual(video.streams.video[0].codec_context.name, 'h264')
                self.assertEqual(sum(1 for _ in video.decode(video=0)), len(data['timestamp']))
            for source_index, stored in zip(data['observation.meta.source_frame_index'], data['observation.images.ultrasound']):
                with Image.open(io.BytesIO(stored['bytes'])) as decoded:
                    self.assertEqual(decoded.format, 'PNG')
                    with Image.open(session/frames[source_index]['path']) as original:
                        np.testing.assert_array_equal(np.asarray(decoded), np.asarray(original.convert('RGB')))
            self.assertEqual(data['observation.meta.contact'],[1,0,0,0,1])
            np.testing.assert_allclose(data['observation.meta.force_torque'][0],[1,1,1,2,2,2])
            np.testing.assert_allclose(data['observation.meta.contact_force_torque'][0],[3,3,3,4,4,4])
            self.assertNotIn('observation.image_plane_pose', data)
            self.assertNotIn('observation.image_plane_transform', data)
            np.testing.assert_allclose(data['observation.state'][0],[0,0,0,0,0,0,1,0])
            self.assertEqual(data['observation.meta.speed_of_sound_m_s'],[0,1490,1490,1490,1490])
            self.assertEqual(data['observation.meta.speed_of_sound_present'],[1]*5)
            frames=json.loads((out/'meta/coordinate_frames.json').read_text())
            self.assertFalse(frames['calibrations_applied'])
            self.assertIsNone(frames['features']['observation.state']['reference_frame'])
            metadata=json.loads((out/'meta/acquisition_metadata.json').read_text())
            self.assertEqual(metadata['imaging_parameters']['probe_info_from_sdk']['elements'],192)
            self.assertEqual(metadata['acquisition_method'],'freehand acquisition')
            self.assertFalse(metadata['robot_commands_recorded'])
            self.assertTrue(metadata['image_plane_calibration']['available'])
            self.assertFalse(metadata['image_plane_calibration']['applied_to_exported_state'])
            self.assertEqual(metadata['image_plane_calibration']['translation_unit'],'mm')
            self.assertTrue((out/metadata['image_plane_calibration']['path']).is_file())
            self.assertEqual(json.loads(next((out/'meta/calibration/additional').glob('*')).read_text())['rigid_body_T_image'], t.tolist())
            np.testing.assert_allclose(data['action'][0],[.001,0,0,0,0,0,1,0],atol=1e-7)
            self.assertEqual(data['observation.meta.action_valid'][-1],0)
            np.testing.assert_array_equal(np.asarray(Image.open(out/'depth/d415/00000004.png')),np.full((32,48),1004))
            camera=json.loads((out/'meta/calibration/camera.json').read_text())
            self.assertEqual(camera['intrinsics']['observation.images.d415']['fx'],40)
            self.assertEqual(camera['recorded_files']['factory_calibration.yaml']['cameras']['d415']['depth'],ci)
            self.assertIn('depth_to_color',camera['recorded_files']['factory_calibration.yaml']['cameras']['d415'])
            self.assertEqual(camera['recorded_files']['optitrack_extrinsics.yaml'],extrinsics)
            self.assertTrue((out/'meta/calibration/acquisition/imu_frames.json').exists())
            self.assertTrue((out/'meta/calibration/force_sensor/recording_tare.yaml').exists())
            self.assertFalse((out/'meta/calibration/force_sensor/force_by_frame.csv').exists())
            self.assertFalse((out/'meta/source').exists())
            self.assertTrue((out/'meta/README.md').exists())
            readme=(out/'meta/README.md').read_text()
            self.assertIn('## ⏱️ Data Synchronization Approach',readme)
            self.assertIn('not a recorded robot command',readme)
            self.assertEqual(readme, (Path(__file__).parent/'dataset_readme_template.md').read_text())
            self.assertEqual(json.loads((out/'meta/calibration/camera_intrinsics.json').read_text()),camera['intrinsics'])
            np.testing.assert_allclose(data['timestamp'],np.arange(5)/20)
            np.testing.assert_array_equal(np.diff(data['observation.meta.export_stamp_ns'],axis=0),50_000_000)
            np.testing.assert_allclose(data['action'][-1],data['observation.state'][-1])
            np.testing.assert_allclose(np.linalg.norm(np.array(data['action'])[:,3:7],axis=1),1)
            self.assertEqual(info['features']['action']['shape'],[8])
            self.assertFalse((out/'meta/source_checksums.json').exists())
            for path in frames['calibration_sources']:
                self.assertTrue((out/path).is_file())
            self.assertEqual(len(data['timestamp']),5)
            self.assertEqual(data['observation.meta.d415_pointcloud_valid'],[1,0,0,0,0])
            self.assertEqual(data['observation.meta.d415_pointcloud_index'],[0,-1,-1,-1,-1])
            cloud_report=json.loads((out/'meta/pointclouds.json').read_text())
            self.assertEqual(cloud_report['missing_frame_clouds'],4)
            exported_cloud=out/cloud_report['clouds'][0]['path']
            with np.load(exported_cloud,allow_pickle=False) as z:
                self.assertEqual(z.files,['xyz'])
                np.testing.assert_array_equal(z['xyz'],np.array([[.1,.2,1]],dtype=np.float32))
            provenance=[json.loads(x) for x in (out/'meta/frame_provenance.jsonl').read_text().splitlines()]
            self.assertEqual(provenance[0]['cameras']['d415']['pointcloud']['depth_index'],0)
            self.assertIsNone(provenance[1]['cameras']['d415']['pointcloud'])
            self.assertEqual(data['observation.meta.association_stamp_ns'],
                [1794407436000000000+i*50_000_000 for i in range(5)])
            for kind in ('color','depth'):
                self.assertEqual(data[f'observation.meta.d415_{kind}_stamp_ns'],
                    [1794407436000000000+i*50_000_000 for i in range(5)])
            # The public CLI must now publish the standardized schema automatically.
            ci['frame_id']='d415_depth_optical_frame'
            color_ci={**ci,'frame_id':'d415_color_optical_frame'}
            (session/'realsense/factory_calibration.yaml').write_text(yaml.safe_dump(dict(cameras={'d415':{'color':color_ci,'depth':ci,'depth_to_color':{'rotation_column_major':np.eye(3).flatten().tolist(),'translation_m':[0,0,0]}}})))
            transform=dict(translation_m=[0,0,0],quaternion_xyzw=[0,0,0,1])
            (session/'realsense/optitrack_extrinsics.yaml').write_text(yaml.safe_dump({'cameras':{'d415':{k:transform for k in ('rigid_body_T_reference_frame','rigid_body_T_color_optical_frame','depth_T_color_optical_frame')}}}))
            (session/'calibration/transforms.yaml').write_text(yaml.safe_dump({'bota_mocap_orientation':{'probe_cad_to_rigid_body_rpy_rad':[0,0,0],'probe_cad_to_force_sensor_quaternion_xyzw':[0,0,2**-0.5,2**-0.5]}}))
            (session/'calibration/phantom_alignment.yaml').write_text(yaml.safe_dump({'probe_stl_reference':{'rpy_rad':[0,0,0],'translation_m':[0,0,0]}}))
            sensor_frames={}
            for key,x in [('imu_accel_gyro',0),('magnetometer',25)]:
                transform=np.eye(4);transform[0,3]=x
                sensor_frames[key]={'parent_frame':'palhd3_local','transform_4x4_mm':transform.tolist()}
            (session/'calibration/imu_frames.json').write_text(json.dumps({'reference_frames':sensor_frames}))
            (session/'calibration/probe_image_plane_calibration.json').write_text(json.dumps({'status':'synthetic test','matrix':np.eye(4).tolist()}))
            final=root/'standardized'
            subprocess.run([sys.executable,str(Path(__file__).with_name('session_to_lerobot.py')),str(session),'--output',str(final),'--fps','20','--cameras','required','--pointclouds','auto'],check=True)
            final_info=json.loads((final/'meta/info.json').read_text())
            standardized=pq.read_table(next((final/'data').rglob('*.parquet'))).to_pydict()
            for key in ('observation.state','action','observation.meta.contact','timestamp','observation.meta.host_stamp_ns'):
                np.testing.assert_array_equal(standardized[key],data[key])
            for name, value in [('us_width_px',48),('us_height_px',32),('probe_elements',192)]:
                key = 'observation.meta.' + name
                self.assertEqual(standardized[key], [value]*len(standardized[key]))
                self.assertEqual(final_info['features'][key]['info']['constant_value'], value)
            self.assertNotIn('observation.meta.probe_center_frequency_raw', standardized)
            self.assertEqual(final_info['clarius_imaging_parameters']['imaging_frequency_mhz'],10)
            self.assertEqual(standardized['observation.meta.imaging_frequency_mhz'], [10.0]*5)
            np.testing.assert_allclose(standardized['observation.meta.imu_accel_gyro'][0],[0,1,0,0,2,0],atol=1e-6)
            np.testing.assert_allclose(standardized['observation.meta.magnetometer'][0],[0,3,0],atol=1e-6)
            np.testing.assert_allclose(standardized['observation.meta.imu_orientation'][0],[0,0,0,1])
            np.testing.assert_allclose(standardized['observation.meta.force_torque'][0],[-1,1,1,-2,2,2],atol=1e-6)
            np.testing.assert_allclose(standardized['observation.meta.force_torque_sensor'][0],[1,1,1,2,2,2])
            self.assertNotIn('observation.meta.imu',standardized)
            self.assertNotIn('observation.meta.source_frame_index',standardized)
            for key,size in [('imu_accel_gyro',6),('magnetometer',3),('imu_orientation',4)]:
                self.assertEqual(len(standardized['observation.meta.'+key][0]),size)
            self.assertEqual(final_info['features']['observation.images.d415_depth']['shape'],[32,48,1])
            for i,png in enumerate(standardized['observation.images.d415_depth']):
                np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png['bytes']))),np.full((32,48),1000+i))
            self.assertFalse((final/'meta/frame_provenance.jsonl').exists())
            self.assertFalse((final/'meta/conversion_report.json').exists())
            self.assertEqual((final/'meta/README.md').read_bytes(),(out/'meta/README.md').read_bytes())
            cloud_index=json.loads((final/'pointclouds/index.json').read_text())['frames']
            with np.load(final/cloud_index[0]['cameras']['d415']) as cloud:
                np.testing.assert_allclose(cloud['xyz'],[[1.1,2.2,4.]])
            self.assertTrue(list((root/'logs').glob('*_validation.log')))
            self.assertFalse(list(root.glob('.standardized-conversion-*')))

            # Camera-only holes must preserve US, force, IMU, pose and episode boundaries.
            assocs[1]['d415_color_association_valid']=0
            assocs[2]['d415_depth_association_valid']=0
            # Mark an association valid but point at a missing bag frame as well.
            assocs[3]['d415_color_index']=99
            assocs[4]['d415_color_association_valid']=0
            assocs[4]['d415_depth_association_valid']=0
            write_csv(session/'synchronization/realsense_by_frame.csv',assocs)
            masked=root/'masked'
            command=[sys.executable,str(recorded_cli),str(session),
                '--output',str(masked),'--fps','20','--cameras','required']
            subprocess.run(command,check=True)
            masked_data=pq.read_table(next((masked/'data').rglob('*.parquet'))).to_pydict()
            for key in ('observation.state','action','observation.meta.imu','observation.meta.force_torque',
                        'observation.meta.source_frame_index','episode_index','timestamp'):
                np.testing.assert_array_equal(masked_data[key],data[key])
            self.assertEqual(masked_data['observation.meta.d415_color_valid'],[1,0,1,0,0])
            self.assertEqual(masked_data['observation.meta.d415_depth_valid'],[1,1,0,1,0])
            self.assertEqual(masked_data['observation.meta.d415_color_index'],[0,-1,2,-1,-1])
            self.assertEqual(masked_data['observation.meta.d415_pointcloud_valid'],[1,0,0,0,0])
            masked_manifest=[json.loads(x) for x in (masked/'meta/frame_provenance.jsonl').read_text().splitlines()]
            self.assertIsNone(masked_manifest[2]['cameras']['d415']['depth_path'])
            self.assertFalse((masked/'depth/d415/00000002.png').exists())
            self.assertTrue(masked_manifest[1]['cameras']['d415']['rgb_placeholder'])
            # Also support a whole stream missing: its shape comes from calibration.
            for row in assocs: row['d415_color_association_valid']=0
            write_csv(session/'synchronization/realsense_by_frame.csv',assocs)
            session_json = session/'session.json'
            legacy = json.loads(session_json.read_text())
            legacy['session_id'] = 'session_' + legacy['session_id']
            del legacy['operator_id']
            session_json.write_text(json.dumps(legacy))
            command[command.index('--output')+1]=str(root/'no_rgb')
            subprocess.run(command,check=True)
            no_rgb=pq.read_table(next((root/'no_rgb/data').rglob('*.parquet'))).to_pydict()
            self.assertEqual(no_rgb['observation.meta.d415_color_valid'],[0]*5)
            self.assertEqual(no_rgb['observation.meta.session_id'], ['20261125_141942_189'] * 5)
            self.assertEqual(no_rgb['observation.meta.operator_id'], [-1] * 5)
            self.assertEqual(len(no_rgb['timestamp']),5)
            # A short hole selects the nearest pixels and associated sensor bundle.
            poses[1]['pose_valid']=0; poses[2]['pose_valid']=0
            write_csv(session/'mocap/rigid_bodies_by_frame.csv',poses)
            held=root/'held'
            command[command.index('--output')+1]=str(held)
            subprocess.run(command+['--max-repeat-ms','100','--allow-upsample'],check=True)
            held_data=pq.read_table(next((held/'data').rglob('*.parquet'))).to_pydict()
            self.assertEqual(held_data['observation.meta.source_frame_index'],[0,0,3,3,4])
            self.assertEqual(held_data['observation.meta.gap_filled'],[0,1,1,0,0])
            self.assertEqual(held_data['observation.meta.repeated_frame'],[0,1,0,1,0])
            self.assertEqual(held_data['observation.meta.action_valid'],[1,1,1,1,0])
            np.testing.assert_array_equal(held_data['action'][:-1],held_data['observation.state'][1:])
            np.testing.assert_allclose(held_data['timestamp'],np.arange(5)/20)
            for i, source in ((1,0),(2,3)):
                self.assertEqual(held_data['observation.images.ultrasound'][i]['bytes'],held_data['observation.images.ultrasound'][source]['bytes'])
                self.assertEqual(held_data['observation.state'][i],held_data['observation.state'][source])
                self.assertEqual(held_data['observation.meta.host_stamp_ns'][i],held_data['observation.meta.host_stamp_ns'][source])
            held_provenance=[json.loads(line) for line in (held/'meta/frame_provenance.jsonl').read_text().splitlines()]
            self.assertEqual([r['gap_filled'] for r in held_provenance],[False,True,True,False,False])
            self.assertEqual(json.loads((held/'meta/conversion_report.json').read_text())['gap_filled_frames'],2)
            # Unfillable slots create separate real LeRobot episodes, preserving source time.
            split_out = root/'split'
            command[command.index('--output')+1] = str(split_out)
            subprocess.run(command+['--max-repeat-ms','0','--allow-upsample'],check=True)
            split_data = pq.read_table(next((split_out/'data').rglob('*.parquet'))).to_pydict()
            self.assertEqual(split_data['episode_index'], [0,1,1])
            self.assertEqual(split_data['observation.meta.source_frame_index'], [0,3,4])
            self.assertEqual(split_data['observation.meta.action_valid'], [0,1,0])
            np.testing.assert_allclose(split_data['timestamp'], [0,0,0.05])
            self.assertEqual(json.loads((split_out/'meta/info.json').read_text())['total_episodes'], 2)
            final_split=root/'standardized_split'
            subprocess.run([sys.executable,str(Path(__file__).with_name('session_to_lerobot.py')),str(session),'--output',str(final_split),'--fps','20','--cameras','required','--max-repeat-ms','0','--allow-upsample'],check=True)
            converted=pq.read_table(next((final_split/'data').rglob('*.parquet'))).to_pydict()
            self.assertEqual(converted['episode_index'],[0,1,1])
            self.assertFalse((final_split/'pointclouds').exists())
            self.assertFalse(any('_pointcloud_' in k for k in converted))
            self.assertTrue((final_split/'POINTCLOUDS.md').is_file())
            np.testing.assert_allclose(converted['timestamp'],[0,0,0.05])
            episode_rows=pq.read_table(next((final_split/'meta/episodes').rglob('*.parquet'))).to_pylist()
            self.assertEqual([r['stats/observation.meta.imu_accel_gyro/count'] for r in episode_rows],[[1],[2]])
            self.assertEqual([r['stats/observation.images.d415_depth/count'] for r in episode_rows],[[1],[1]])

            # Upgrade an older export without altering embedded pixels or numeric data.
            from add_probe_and_us_video import update
            update(out, 'Clarius PAL HD3')
            upgraded=pq.read_table(next((out/'data').rglob('*.parquet'))).to_pydict()
            self.assertEqual(upgraded['observation.meta.probe_type'], ['Clarius PAL HD3'] * 5)
            for key in data:
                if key != 'observation.meta.probe_type':
                    self.assertEqual(upgraded[key], data[key])


if __name__=='__main__': unittest.main()
