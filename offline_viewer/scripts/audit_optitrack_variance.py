import csv,json,hashlib,itertools,argparse,io
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
parser=argparse.ArgumentParser(description='Audit OptiTrack pose variation and RB-local marker jitter without modifying calibration.')
parser.add_argument('csv',type=Path)
source=parser.parse_args().csv
payload=source.read_bytes()
rows=list(csv.DictReader(io.StringIO(payload.decode())))
if len(rows)<2: raise SystemExit('At least two samples are required.')
times=np.array([int(r['mocap_stamp_sec'])*10**9+int(r['mocap_stamp_nanosec']) for r in rows],dtype=np.int64)
_,indices=np.unique(times,return_index=True);rows=[rows[i] for i in sorted(indices)]
print('OptiTrack variance audit')
print('Source:',source)
print('SHA256:',hashlib.sha256(payload).hexdigest())
print('Rows:',len(times),'unique timestamps:',len(rows),'duration s:',(times.max()-times.min())/1e9)
print('Sample variances use N-1. Marker axes are rigid-body local; positions are world axes.')
print('3D jitter = sqrt(var_x + var_y + var_z), not absolute accuracy. Physical motion is not removed from body pose statistics.')
for body,n in [('phantom',4),('probe',6)]:
 local=[];world=[];pos=[];qs=[];ids=[];used=[]
 for k,row in enumerate(rows):
  m=sorted(json.loads(row[body+'_markers_json']),key=lambda m:m['marker_index'])
  if len(m)!=n:continue
  xyz=np.array([[v[a] for a in 'xyz'] for v in m]);p=np.array([float(row[body+'_'+a]) for a in 'xyz']);q=np.array([float(row[body+'_q'+a]) for a in 'xyzw'])
  if not np.isfinite(np.r_[xyz.ravel(),p,q]).all() or np.linalg.norm(q)<1e-9:continue
  rot=Rotation.from_quat(q)
  local.append(rot.inv().apply(xyz-p)*1000);world.append(xyz*1000);pos.append(p*1000);qs.append(q);ids.append([v['marker_index'] for v in m]);used.append(k)
 if len(local)<2:
  print(body, ': fewer than two complete finite frames; statistics unavailable');continue
 local=np.array(local);world=np.array(world);pos=np.array(pos);rot=Rotation.from_quat(qs)
 angles=(rot[:-1].inv()*rot[1:]).magnitude()*180/np.pi
 jumps=np.where(angles>5)[0]
 print('\n'+body.upper(), 'complete finite frames:',len(pos),'rejected:',len(rows)-len(pos))
 print('World position SD xyz [mm]:',np.round(pos.std(0,ddof=1),6))
 print('World position variance xyz [mm^2]:',np.round(pos.var(0,ddof=1),8))
 print('World position peak-to-peak xyz [mm]:',np.round(np.ptp(pos,axis=0),6))
 print('Orientation step [deg] median/p95/max:',np.round(np.percentile(angles,[50,95,100]),6),'steps >5deg:',len(jumps))
 print('Orientation jumps at sample pairs (1-based):',[(used[i]+1,used[i+1]+1,round(angles[i],3)) for i in jumps[:20]])
 angular=(rot.mean().inv()*rot).as_rotvec()*180/np.pi
 print('Orientation RMS relative to rotation mean [deg]:',np.sqrt(np.mean(np.sum(angular**2,axis=1))))
 # Compare identity matching in body coordinates against first frame; avoids assuming stable IDs.
 perms=np.array(list(itertools.permutations(range(n))))
 aligned=[];changed=0
 for points in local:
  costs=np.sum((points[perms]-local[0])**2,axis=(1,2));p=perms[costs.argmin()];changed+=not np.array_equal(p,np.arange(n));aligned.append(points[p])
 aligned=np.array(aligned)
 print('Frames requiring spatial identity reassignment in RB coordinates:',changed)
 print('Marker IDs below are first-frame OptiTrack IDs (not CAD marker numbers).')
 print('ID | variance x y z [mm^2] | 3D jitter [mm] | max distance from mean [mm]')
 for i in range(n):
  v=aligned[:,i].var(0,ddof=1);d=np.linalg.norm(aligned[:,i]-aligned[:,i].mean(0),axis=1)
  print(ids[0][i], '|',*[f'{x:.6f}' for x in v],'|',f'{np.sqrt(v.sum()):.4f}','|',f'{max(d):.4f}')
 pair=[]
 for i in range(n):
  for j in range(i):
   lengths=np.linalg.norm(aligned[:,i]-aligned[:,j],axis=1);pair.append((lengths.std(ddof=1),ids[0][j],ids[0][i]))
 print('Pair-distance SD median/max [mm]:',np.median([x[0] for x in pair]),max(pair))
 if len(jumps):
  for i in jumps[:3]:
   # World-set continuity independent of identities.
   nearest=min(np.sqrt(np.mean(np.sum((world[i+1][p]-world[i])**2,axis=1))) for p in perms)
   print('World marker-set RMS movement across orientation jump [mm]:',nearest)
