import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1';os.environ['HF_HOME']='/tmp/native-trial-hf'
import json,io,hashlib
from pathlib import Path
import numpy as np,pyarrow.parquet as pq
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import argparse
parser=argparse.ArgumentParser(description='Verify native trial values, depth decoding and removal of source references')
parser.add_argument('original', type=Path)
parser.add_argument('trial', type=Path)
parser.add_argument('--report',type=Path,default=Path('/tmp/native_trial_validation.json'))
args=parser.parse_args()
src=args.original.resolve()
out=args.trial.resolve()
info=json.loads((out/'meta/info.json').read_text())
assert (out/'meta/README.md').read_bytes()==(src/'meta/README.md').read_bytes()
assert not list(out.rglob('*.yaml'))
assert not any(p.is_symlink() for p in out.rglob('*'))
for annotation in src.rglob('*'):
 if annotation.is_file() and ('annot' in annotation.name.lower() or 'label' in annotation.name.lower()):
  assert annotation.read_bytes()==(out/annotation.relative_to(src)).read_bytes(), annotation
for p in [out/'meta/info.json',out/'meta/stats.json',out/'pointclouds/index.json']:
 text=p.read_text()
 for prohibited in ['source_path','source_frame','/data/','/home/','original','acquisition_metadata','frame_provenance']:
  assert prohibited not in text,(p,prohibited)
index=json.loads((out/'pointclouds/index.json').read_text())['frames']
orig=[json.loads(l) for l in (src/'meta/frame_provenance.jsonl').open()]
capture_clocks=['observation.meta.host_stamp_ns']+[f'observation.meta.{c}_{k}_stamp_ns' for c in ('d415','d435') for k in ('color','depth')]
assert all(k in info['features'] and info['features'][k]['dtype']=='int64' for k in capture_clocks)
assert (out/'meta/calibration/camera_intrinsics.json').is_file()
retained=capture_clocks+['observation.state','action','observation.meta.contact','timestamp','frame_index','episode_index']
split_imu='observation.meta.imu_orientation' in info['features']
if not split_imu:retained.append('observation.meta.imu')
else:
 from imu_features import configuration, convert
 imu_transforms=configuration(src.parent.parent/src.name)
 imu_original=pq.read_table(next((src/'data').rglob('*.parquet')),columns=['observation.meta.imu','observation.state']).to_pylist()
a=pq.read_table(next((src/'data').rglob('*.parquet')),columns=retained).to_pylist()
force_keys=['observation.meta.force_torque','observation.meta.contact_force_torque']
force_original=pq.read_table(next((src/'data').rglob('*.parquet')),columns=force_keys).to_pylist()
rows=[];count=0;missing_pose={};depth_equal=0;world_cloud_checks=0
for p in sorted((out/'data').rglob('*.parquet')):
 for batch in pq.ParquetFile(p).iter_batches(batch_size=16):
  for r in batch.to_pylist():
   assert all(r[k]==a[count][k] for k in retained)
   if split_imu:
    for key,expected in convert(imu_original[count],imu_transforms).items():
     assert np.allclose(r[key],expected,atol=2e-6),(count,key)
   if 'observation.meta.world_from_force_rotation' in r:
    rot=np.array(r['observation.meta.world_from_force_rotation']).reshape(3,3)
    for key in force_keys:
     sensor=np.array(force_original[count][key])
     assert r[key+'_sensor']==force_original[count][key]
     assert np.allclose(r[key],np.r_[rot@sensor[:3],rot@sensor[3:]],atol=2e-5)
    assert r['observation.meta.us_depth_mm']>0

   assert all(index[count][k]==r[k] for k in ['timestamp','frame_index','episode_index'])
   for k,v in r.items():
    if 'world_from_' in k and isinstance(v,list) and len(v)==16:
     m=np.array(v).reshape(4,4)
     if np.any(m):
      assert np.allclose(m[3],[0,0,0,1],atol=1e-6)
      assert np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-5)
    if k.endswith('_pose_valid'):missing_pose[k]=missing_pose.get(k,0)+(not v)
   for cam in ['d415','d435']:
    d=r[f'observation.images.{cam}_depth']; assert d['path'] is None
    original=orig[count]['cameras'][cam]
    if original['depth_valid']:
     assert d['bytes']==(src/original['depth_path']).read_bytes();depth_equal+=1
    else:assert not np.asarray(Image.open(io.BytesIO(d['bytes']))).any()
    rel=index[count]['cameras'][cam]
    if rel:
     assert (out/rel).is_file()
     if 'observation.meta.world_from_force_rotation' in r and count in [10,1000,2341]:
      with np.load(out/rel) as cloud, np.load(src/original['pointcloud']['path']) as native:
       transform=np.array(r[f'observation.meta.world_from_{cam}_depth']).reshape(4,4)
       expected=native['xyz'].astype(float)@transform[:3,:3].T+transform[:3,3]
       assert np.allclose(cloud['xyz'],expected,atol=1e-5)
       assert cloud.files==['xyz']
       world_cloud_checks+=1
   count+=1
 print('validated parquet',count,flush=True)
assert count==info['total_frames']
ds=LeRobotDataset('local/session_002_operator_002',root=out,video_backend='pyav',depth_output_unit='mm')
checks=[]
for i in [0,1,10,100,1000,count//2,count-1]:
 item=ds[i]
 for cam in ['d415','d435']:
  image=item[f'observation.images.{cam}_depth'];assert tuple(image.shape)==(1,720,1280)
  p=orig[i]['cameras'][cam]['depth_path']
  expected=np.asarray(Image.open(src/p),dtype=np.float32) if p else np.zeros((720,1280),np.float32)
  assert np.array_equal(image.numpy()[0],expected),(i,cam)
 checks.append(i)
report=dict(world_cloud_checks=world_cloud_checks,annotations_preserved=True,frames=count,depth_pngs_preserved=depth_equal,loader_rows_checked=checks,depth_keys=ds.meta.depth_keys,missing_camera_pose=missing_pose,readme_identical=True,retained_data_identical=True,no_source_paths_or_indices=True,open_h_capture_clocks_preserved=True)
args.report.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
