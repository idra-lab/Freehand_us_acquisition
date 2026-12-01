"""Separate inertial streams using documented Cast axes and session CAD geometry."""
import json
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

PREFIX='observation.meta.'
CAST_TO_CAD=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])

def configuration(acquisition):
    frames=json.loads((acquisition/'calibration/imu_frames.json').read_text())['reference_frames']
    fit=yaml.safe_load((acquisition/'calibration/phantom_alignment.yaml').read_text())['probe_stl_reference']
    cad=np.eye(4);cad[:3,:3]=Rotation.from_euler('xyz',fit['rpy_rad']).as_matrix();cad[:3,3]=fit['translation_m']
    # Documented Clarius axes: X toward head (+CAD Y), Z toward buttons (+CAD Z).
    transforms={}
    for key in ('imu_accel_gyro','magnetometer'):
        frame=frames[key]
        assert frame['parent_frame']=='palhd3_local'
        local=np.asarray(frame['transform_4x4_mm'],dtype=float);local[:3,3]/=1000
        assert np.allclose(local[:3,:3],np.eye(3)), 'Review Cast-to-CAD mapping if CAD sensor axes change'
        transforms[key]=cad@local
    return transforms

def features(transforms):
    result={}
    def add(name,size,names,**info):
        result[PREFIX+name]=dict(dtype='float32',shape=[size],names=names,info=info)
    add('imu_accel_gyro',6,['gx','gy','gz','ax','ay','az'],frame='optitrack_world',measurement_origin='imu_accel_gyro',gyroscope_units='rad/s',acceleration_units='g including gravity',processing='Rotation only; no gravity subtraction or transfer of acceleration to a different origin')
    add('magnetometer',3,['mx','my','mz'],frame='optitrack_world',measurement_origin='magnetometer',units='Gauss',units_reference='https://github.com/clariusdev/imu',processing='Rotation only; Cast calibration preserved')
    add('imu_orientation',4,['qx','qy','qz','qw'],frame='clarius_imu',orientation_reference='native Clarius magnetic/gravity reference',optitrack_alignment_available=False,quaternion_order='xyzw')
    add('imu_cad_from_clarius_rotation',9,None,parent_frame='sensor_cad_axes',child_frame='clarius_api_axes',convention='Row-major 3x3; applies to gyroscope, accelerometer and magnetometer vectors',reference='https://github.com/clariusdev/imu')
    for key in transforms:
        add('probe_from_'+key,16,None,parent_frame='probe_rigid_body',child_frame=key+'_cad',translation_unit='m',convention='Row-major 4x4; column vectors; PAL_FINAL CAD sensor frame')
        add('world_from_'+key,16,None,parent_frame='optitrack_world',child_frame=key+'_cad',translation_unit='m',convention='Row-major 4x4; column vectors; PAL_FINAL CAD sensor frame')
    return result

def convert(row,transforms):
    native=np.asarray(row[PREFIX+'imu'],dtype=float)
    state=row['observation.state'];world=np.eye(4)
    world[:3,:3]=Rotation.from_quat(state[3:7]).as_matrix();world[:3,3]=state[:3]
    result={PREFIX+'imu_orientation':native[9:13].tolist(),PREFIX+'imu_cad_from_clarius_rotation':CAST_TO_CAD.reshape(-1).tolist()}
    for key,probe in transforms.items():
        pose=world@probe;rotation=pose[:3,:3]@CAST_TO_CAD
        result[PREFIX+'probe_from_'+key]=probe.reshape(-1).tolist()
        result[PREFIX+'world_from_'+key]=pose.reshape(-1).tolist()
        result[PREFIX+key]=(np.r_[rotation@native[:3],rotation@native[3:6]] if key=='imu_accel_gyro' else rotation@native[6:9]).tolist()
    return result
