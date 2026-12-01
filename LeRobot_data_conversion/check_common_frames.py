"""Read-only common-frame diagnostic trial; writes candidates and metrics separately."""
from pathlib import Path
import argparse,json,csv,yaml
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R, Slerp
from PIL import Image
PROJECT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--session',type=Path,required=True,help='Original acquisition session')
parser.add_argument('--dataset',type=Path,required=True,help='Trial LeRobot export')
parser.add_argument('--original',type=Path,required=True,help='Original LeRobot export')
parser.add_argument('--output',type=Path,required=True,help='Directory for diagnostic results')
args=parser.parse_args()
root=args.session.expanduser().resolve()
dataset=args.dataset.expanduser().resolve()
original=args.original.expanduser().resolve()
out=args.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
def rows(p):return list(csv.DictReader(p.open()))
def percentile(a):
 a=np.asarray(a);return dict(zip(['p50','p95','max'],map(float,np.percentile(a,[50,95,100])))) if len(a) else None
def vec(row,keys):return np.array([float(row[k]) for k in keys])
info=json.loads((dataset/'meta/info.json').read_text());cols=[k for k,v in info['features'].items() if v['dtype'] not in ('image','video')]
t=pa.concat_tables([pq.read_table(p,columns=cols) for p in sorted((dataset/'data').rglob('*.parquet'))]).to_pylist()
state=np.array([r['observation.state'] for r in t]);wr=R.from_quat(state[:,3:7]);st=np.array([r['timestamp'] for r in t]);n=len(t)
force=np.array([r['observation.meta.contact_force_torque'] for r in t]);valid=np.array([r['observation.meta.contact_force_valid'] for r in t],bool)
rps=np.array(t[0]['observation.meta.probe_from_force_rotation']).reshape(3,3);pr=R.from_matrix(rps)
world_sensor=wr*pr
fw=world_sensor.apply(force[:,:3]);tw=world_sensor.apply(force[:,3:]);back=world_sensor.inv().apply(fw)
report={'frames':n,'scope':'Read-only diagnostic trial; no dataset or acquisition files changed. Force world components retain sensor torque origin.'}
report['force']={'roundtrip_max_N':float(np.max(abs(back[valid]-force[valid,:3]))),'norm_preservation_max_N':float(np.max(abs(np.linalg.norm(fw[valid],axis=1)-np.linalg.norm(force[valid,:3],axis=1)))),'compensated_norm_N':percentile(np.linalg.norm(fw[valid],axis=1))}
for label in [0,1]:
 m=valid & np.array([r['observation.meta.contact']==label for r in t]);report['force'][f'label_{label}_norm_N']=percentile(np.linalg.norm(fw[m],axis=1));report['force'][f'label_{label}_frames']=int(m.sum())
report['force']['label_caveat']='Contact labels themselves use compensated force and image heuristics; not independent contact ground truth.'
# Compare actual acquisition sensor->probe rotation, compensation and gravity.
raw=rows(root/'force_sensor/wrench.csv');raw=[x for x in raw if x['gravity_compensation_valid']=='1']
rot_errors=[];rot_angles=[];comp_errors=[]
for x in raw:
 q=vec(x,['probe_sensor_q'+a for a in 'xyzw']);rr=R.from_quat(q)
 f=vec(x,['contact_force_'+a+'_n' for a in 'xyz']);fp=vec(x,['probe_contact_force_'+a+'_n' for a in 'xyz'])
 rot_errors.append(np.linalg.norm(rr.apply(f)-fp));rot_angles.append(np.rad2deg((pr.inv()*rr).magnitude()))
 comp=vec(x,['force_'+a+'_n' for a in 'xyz'])-vec(x,['bias_force_'+a+'_n' for a in 'xyz'])-vec(x,['gravity_force_'+a+'_n' for a in 'xyz'])
 comp_errors.append(np.linalg.norm(comp-f))
report['force']['recorded_probe_rotation_error_N']=percentile(rot_errors);report['force']['calibration_vs_recorded_rotation_deg']=percentile(rot_angles);report['force']['compensation_equation_error_N']=percentile(comp_errors)
# Check exported force transformed into probe axes against by-frame acquisition values.
sourceids=pq.read_table(next((original/'data').rglob('*.parquet')),columns=['observation.meta.source_frame_index'])['observation.meta.source_frame_index'].to_pylist()
frows={int(x['frame_index']):x for x in rows(root/'force_sensor/force_by_frame.csv')};fp=pr.apply(force[:,:3]);diff=[]
for i,idx in enumerate(sourceids):
 if valid[i]:diff.append(np.linalg.norm(fp[i]-vec(frows[idx],['probe_contact_force_'+a+'_mean_n' for a in 'xyz'])))
report['force']['export_vs_acquired_probe_force_error_N']=percentile(diff)
# IMU mechanical chain uses current IMU->CAD rotation, session CAD->RB2 only.
cal=yaml.safe_load((PROJECT/'calibration/clarius_imu/imu_to_cad.yaml').read_text());align=yaml.safe_load((root/'calibration/phantom_alignment.yaml').read_text())
rpi=R.from_euler('xyz',align['probe_stl_reference']['rpy_rad'])*R.from_matrix(np.array(cal['rotation_matrix_imu_cad']))
im=np.array([x['observation.meta.imu'] for x in t]);iv=np.array([x['observation.meta.imu_valid'] for x in t],bool)
indices=np.flatnonzero(iv);ir=R.from_quat(im[iv,9:13]);candidates=wr[iv]*rpi*ir.inv();half=len(indices)//2
world_mag=candidates[:half].mean();pred=world_mag*ir*rpi.inv();errors=np.rad2deg((wr[iv].inv()*pred).magnitude())
report['imu']={'mechanical_assumption':'current project IMU-to-CAD rotation + session CAD-to-RB2; not a session-snapshotted IMU calibration','ignored_legacy_rb_id':cal.get('rigid_body_id'),'train_frames':half,'test_frames':len(indices)-half,'train_orientation_error_deg':percentile(errors[:half]),'heldout_orientation_error_deg':percentile(errors[half:]),'all_session_fit_orientation_error_deg':percentile(np.rad2deg((wr[iv].inv()*candidates.mean()*ir*rpi.inv()).magnitude())),'estimated_world_from_magnetic_xyzw':world_mag.as_quat().tolist()}
wi=wr*rpi;accworld=wi.apply(im[:,3:6])*9.80665;gyroworld=wi.apply(im[:,:3]);imu_error=np.full(n,np.nan);imu_error[iv]=errors
# Independent gyro check: compare measured gyro to angular velocity from OptiTrack; skip repeats and gaps.
dt=np.diff(st);omega=(wr[1:]*wr[:-1].inv()).as_rotvec()/dt[:,None];gavg=(gyroworld[1:]+gyroworld[:-1])/2
mask=iv[1:]&iv[:-1]&np.array([x['observation.meta.action_valid'] for x in t[:-1]],bool)
report['imu']['gyro_vs_optitrack_error_rad_s']=percentile(np.linalg.norm(omega[mask]-gavg[mask],axis=1))
report['imu']['gyro_vs_optitrack_opposite_sign_error_rad_s']=percentile(np.linalg.norm(omega[mask]+gavg[mask],axis=1))
slow=np.r_[False,np.linalg.norm(omega,axis=1)<0.05]&iv
report['imu']['slow_motion_frames']=int(slow.sum());report['imu']['slow_motion_acceleration_norm_m_s2']=percentile(np.linalg.norm(accworld[slow],axis=1));report['imu']['slow_motion_mean_world_acceleration_m_s2']=accworld[slow].mean(axis=0).tolist()
# Homogeneous transform closure and geometry.
wp=np.array([x['observation.meta.world_from_probe'] for x in t]).reshape(-1,4,4);wu=np.array([x['observation.meta.world_from_us_image'] for x in t]).reshape(-1,4,4);pu=np.array(t[0]['observation.meta.probe_from_us_image']).reshape(4,4)
report['ultrasound']={'composition_max_error':float(np.max(abs(wp@pu-wu))),'image_center_offset_from_rigid_body_m':pu[:3,3].tolist(),'depth_mm':720*float(t[0]['observation.meta.pixel_spacing_mm'])}
report['cameras']={}
for cam in ['d415','d435']:
 wc=np.array([x[f'observation.meta.world_from_{cam}_color'] for x in t]).reshape(-1,4,4);wd=np.array([x[f'observation.meta.world_from_{cam}_depth'] for x in t]).reshape(-1,4,4);dc=np.array(t[0][f'observation.meta.{cam}_depth_from_color']).reshape(4,4)
 mask=np.array([x[f'observation.meta.{cam}_color_pose_valid'] and x[f'observation.meta.{cam}_depth_pose_valid'] and x[f'observation.meta.{cam}_color_stamp_ns']==x[f'observation.meta.{cam}_depth_stamp_ns'] for x in t],bool)
 report['cameras'][cam]={'same_capture_time_pairs':int(mask.sum()),'depth_to_color_world_closure_max':float(np.max(abs((wd@dc)[mask]-wc[mask]))) if mask.any() else None}
# Sample pointcloud/depth agreement, using native optical coordinates and calibrated intrinsics.
manifest=json.loads((dataset/'pointclouds/index.json').read_text())['frames'];prov=[json.loads(l) for l in (original/'meta/frame_provenance.jsonl').open()]
report['pointclouds']={}
for cam in ['d415','d435']:
 error=[];pcount=0;roundtrip=[];frames=[]
 K=np.array(t[0][f'observation.meta.{cam}_depth_intrinsics']).reshape(3,3)
 for i in np.linspace(10,n-11,8,dtype=int):
  path=manifest[i]['cameras'][cam];dpath=prov[i]['cameras'][cam]['depth_path']
  if not path or not dpath:continue
  with np.load(dataset/path) as cloud:xyz=cloud['xyz'][::max(1,len(cloud['xyz'])//10000)].astype(float)
  depth=np.asarray(Image.open(original/dpath));uv=xyz@K.T;uv=uv[:,:2]/uv[:,2:];pixels=np.rint(uv).astype(int);mask=(pixels[:,0]>=0)&(pixels[:,0]<depth.shape[1])&(pixels[:,1]>=0)&(pixels[:,1]<depth.shape[0])&(xyz[:,2]>0)
  z=depth[pixels[mask,1],pixels[mask,0]]*.001;error.extend(abs(z-xyz[mask,2]).tolist());pcount+=int(mask.sum());frames.append(int(i))
  m=np.array(t[i][f'observation.meta.world_from_{cam}_depth']).reshape(4,4)
  if t[i][f'observation.meta.{cam}_depth_pose_valid']:
   world=xyz@m[:3,:3].T+m[:3,3];back=(world-m[:3,3])@m[:3,:3];roundtrip.append(float(np.max(abs(back-xyz))))
 report['pointclouds'][cam]={'frames':frames,'points_tested':pcount,'projected_depth_error_m':percentile(error),'world_roundtrip_max_m':max(roundtrip) if roundtrip else None}
# Supplemental directional plausibility and true acquisition-interval gyro check.
normal=R.from_euler('xyz',align['probe_stl_reference']['rpy_rad']).apply([0,-1,0]);nw=wr.apply(np.tile(normal,(n,1)))
normalforce=np.sum(fw*nw,axis=1);fm=np.linalg.norm(fw,axis=1);contact=np.array([x['observation.meta.contact']==1 for x in t])&valid
report['force']['contact_signed_normal_N']=percentile(normalforce[contact]);report['force']['contact_abs_normal_fraction']=percentile(abs(normalforce[contact])/fm[contact])
association=pq.read_table(next((original/'data').rglob('*.parquet')),columns=['observation.meta.association_stamp_ns'])['observation.meta.association_stamp_ns'].to_numpy()
true_dt=np.diff(association)*1e-9;mask=iv[1:]&iv[:-1]&(true_dt>0)&(true_dt<.1)&np.array([x['observation.meta.action_valid'] for x in t[:-1]],bool)
omega_true=(wr[1:]*wr[:-1].inv()).as_rotvec()[mask]/true_dt[mask,None]
report['imu']['gyro_error_using_acquisition_intervals_rad_s']=percentile(np.linalg.norm(omega_true-gavg[mask],axis=1))
report['limits']=['Rotation and reprojection checks do not establish physical camera or ultrasound calibration accuracy.','Force contact labels are heuristic, not independent reference measurements.','IMU magnetic-world alignment fitted on first half, tested on second half; current mechanical file contains a legacy RB5 transform that was explicitly not used.','Torque vectors rotated only; torque origin remains the sensor.']
(out/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
records=[]
for i,row in enumerate(t):
 records.append(dict(episode_index=row['episode_index'],frame_index=row['frame_index'],timestamp=row['timestamp'],force_world_N=fw[i].tolist(),torque_world_at_sensor_Nm=tw[i].tolist(),force_valid=int(valid[i]),imu_accel_world_m_s2=accworld[i].tolist(),imu_gyro_world_rad_s=gyroworld[i].tolist(),imu_valid=int(iv[i]),imu_orientation_error_deg=float(imu_error[i]) if iv[i] else None))
pq.write_table(pa.Table.from_pylist(records),out/'candidate_world_values.parquet')
(out/'checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
