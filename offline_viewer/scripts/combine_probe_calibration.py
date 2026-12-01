"""Equal-pose-weight probe calibration from multiple captures; explicit --save required."""
import argparse,csv,hashlib,io,itertools,json,re,shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('captures',nargs='+',type=Path)
p.add_argument('--save',action='store_true')
a=p.parse_args()
asset=ROOT/'offline_viewer/assets/probe/palhd3_export'
config=ROOT/'offline_viewer/config/phantom_alignment.yaml'
config_text=config.read_text();cfg=yaml.safe_load(config_text)
cad=np.array([[float(r[k+'_mm'])*.001 for k in 'xyz'] for r in csv.DictReader((asset/'palhd3_frames.csv').open()) if r['category']=='marker' and r['coordinate_frame']=='local'])
assert cad.shape==(6,3)
perms=np.array(list(itertools.permutations(range(6))));centered=cad-cad.mean(0)
def fit(x,y):
 u,s,v=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)));d=np.eye(3);d[-1,-1]=np.linalg.det(u@v);r=u@d@v
 return r,y.mean(0)-x.mean(0)@r

def identify(points):
 target=points[perms];tc=target-target.mean(1,keepdims=True)
 u,s,v=np.linalg.svd(np.einsum('ni,pnj->pij',centered,tc));d=np.tile(np.eye(3),(720,1,1));d[:,2,2]=np.linalg.det(u@v)
 r=u@d@v;cost=np.sum((np.einsum('ni,pij->pnj',centered,r)-tc)**2,axis=(1,2));rank=np.argsort(cost)
 if np.sqrt(cost[rank[1]]/6)-np.sqrt(cost[rank[0]]/6)<.001:
  raise ValueError('Ambiguous probe marker identity; refusing calibration.')
 return target[rank[0]],perms[rank[0]]

poses=[];labels=[];kept_rows=[];seen=set();sources=[];skipped=duplicates=0;first_mapping=None
for path in a.captures:
 payload=path.read_bytes();rows=list(csv.DictReader(io.StringIO(payload.decode())))
 sources.append({'path':str(path.resolve()),'sha256':hashlib.sha256(payload).hexdigest(),'rows':len(rows)})
 last=None;group=[];pose=1
 def finish():
  if group:poses.append(np.array(group));labels.append(f'{path.name}:pose{pose}')
 for row in rows:
  pos=np.array([float(row['probe_'+k]) for k in 'xyz']);quat=np.array([float(row['probe_q'+k]) for k in 'xyzw'])
  if not np.isfinite(np.r_[pos,quat]).all() or np.linalg.norm(quat)<1e-9:skipped+=1;continue
  rot=Rotation.from_quat(quat)
  if last is not None and (np.linalg.norm(pos-last[0])>.01 or (last[1].inv()*rot).magnitude()>np.deg2rad(5)):
   finish();group=[];pose+=1
  last=(pos,rot)
  stamp=(row['mocap_stamp_sec'],row['mocap_stamp_nanosec'])
  if stamp in seen:duplicates+=1;continue
  seen.add(stamp)
  markers=sorted(json.loads(row['probe_markers_json']),key=lambda m:m['marker_index'])
  if row['probe_rigid_body_name']!='2' or len(markers)!=6 or len({m['marker_index'] for m in markers})!=6:skipped+=1;continue
  xyz=np.array([[m[k] for k in 'xyz'] for m in markers])
  if not np.isfinite(xyz).all():skipped+=1;continue
  ordered,assignment=identify(rot.inv().apply(xyz-pos))
  if first_mapping is None:first_mapping=[markers[i]['marker_index'] for i in assignment]
  group.append(ordered);kept_rows.append(row)
 finish()
if len(poses)<3 or min(map(len,poses))<10:raise ValueError('Need >=3 usable poses, each with >=10 complete frames.')
means=np.array([x.mean(0) for x in poses]);mean=means.mean(0)
r,t=fit(cad,mean);corrected=(mean-t)@r.T
rpy=Rotation.from_matrix(r.T).as_euler('xyz')
original_rmse=np.sqrt(np.mean(np.sum((cad@r+t-mean)**2,axis=1)))*1000
if original_rmse>=5:raise ValueError('Original CAD mean rigid fit exceeds 5 mm; refusing save.')
training=[np.sqrt(np.mean(np.sum((x-mean)**2,axis=2)))*1000 for x in poses]
held=[];baseline=[]
for i,obs in enumerate(poses):
 train=np.delete(means,i,axis=0).mean(0);rr,tt=fit(cad,train)
 held.append(np.sqrt(np.mean(np.sum((obs-train)**2,axis=2)))*1000)
 baseline.append(np.sqrt(np.mean(np.sum((obs-(cad@rr+tt))**2,axis=2)))*1000)
report={'method':'Equal weight per pose, mean RB-local centers, proper rigid fit to original CAD; offsets expressed in original CAD frame.',
 'pose_detection':'New segment at >10 mm translation or >5 degrees rotation between consecutive samples; files segmented independently.',
 'sources':sources,'frame_count':len(kept_rows),'pose_count':len(poses),'incomplete_or_invalid':skipped,'duplicates':duplicates,
 'training_equal_pose_rmse_mm':float(np.sqrt(np.mean(np.square(training)))),
 'leave_one_pose_out_rmse_mm':float(np.sqrt(np.mean(np.square(held)))),
 'leave_one_pose_out_original_cad_rmse_mm':float(np.sqrt(np.mean(np.square(baseline)))),
 'poses':[{'label':label,'frames':len(obs),'training_rmse_mm':tr,'held_out_rmse_mm':he} for label,obs,tr,he in zip(labels,poses,training,held)],
 'offsets_cad_mm':((corrected-cad)*1000).tolist(),
 'note':'Both input captures are training data after combining. Cross-validation is not a third independent capture. No transducer-location calibration.'}
reports=ROOT/'offline_viewer/reports';reports.mkdir(exist_ok=True)
(reports/'probe_combined_calibration.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
if not a.save:
 print('Dry run: calibration unchanged. Use --save to apply.')
 raise SystemExit(0)
# Prepare all outputs before touching active calibration.
output=io.StringIO();writer=csv.DictWriter(output,fieldnames=kept_rows[0]);writer.writeheader();writer.writerows(kept_rows)
combined=ROOT/'optitrack_probe_combined_samples.csv'
corrected_csv=asset/'palhd3_frames_corrected.csv';corrected_json=asset/'palhd3_frames_corrected.json'
existing=list(csv.DictReader(corrected_csv.open()));assert len(existing)==6
for row,point in zip(existing,corrected):
 row['center_definition']='Equal-pose-weight multi-capture mean marker center in original probe CAD frame'
 for k,v in zip('xyz',point):
  row[k+'_meters']=str(v);row[k+'_millimeters']=str(v*1000);row[k+'_blender_units']=str(v*1000)
 for k,v in zip(['m03','m13','m23'],point):row[k]=str(v)
buffer=io.StringIO();w=csv.DictWriter(buffer,fieldnames=existing[0]);w.writeheader();w.writerows(existing)
metadata={'description':report['method'],'source_csv':'palhd3_frames.csv','rigid_fit_rmse_mm':original_rmse,'frame_count':len(kept_rows),'pose_count':len(poses),'sources':sources,'frames':[{'name':f'marker{i+1}','position_meters':v.tolist()} for i,v in enumerate(corrected)]}
changes={'probe_stl_reference':{'marker_frames_csv':json.dumps(str(corrected_csv)),'marker_mocap_indices':str(first_mapping),'translation_m':json.dumps(t.tolist()),'rpy_rad':json.dumps(rpy.tolist())},'probe_tracking_point':{'point_in_probe_rigid_body_m':json.dumps((np.array(cfg['probe_stl_reference']['active_surface_center_cad_m'])@r+t).tolist())}}
section=None;lines=[]
for line in config_text.splitlines():
 if line and not line.startswith((' ','#')) and line.endswith(':'):section=line[:-1]
 m=re.match(r'  (\w+):',line)
 if m and m[1] in changes.get(section,{}):line='  '+m[1]+': '+changes[section][m[1]]
 lines.append(line)
new_config='\n'.join(lines)+'\n';new=yaml.safe_load(new_config)
assert new['phantom_stl_alignment']==cfg['phantom_stl_alignment']
assert np.allclose(Rotation.from_euler('xyz',new['probe_stl_reference']['rpy_rad']).apply(corrected)+new['probe_stl_reference']['translation_m'],mean,atol=1e-10)
backup=ROOT/'_archive'/('probe_combined_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));backup.mkdir(parents=True)
for src in [config,corrected_csv,corrected_json,combined,*a.captures]:
 if src.exists():shutil.copy2(src,backup/src.name)
for path,text in [(corrected_csv,buffer.getvalue()),(corrected_json,json.dumps(metadata,indent=2)+'\n'),(combined,output.getvalue()),(config,new_config)]:
 temp=path.with_name(path.name+'.tmp');temp.write_text(text);temp.replace(path)
shutil.copy2(reports/'probe_combined_calibration.json',backup/'new_calibration_report.json')
print('SAVED. Backup:',backup)
