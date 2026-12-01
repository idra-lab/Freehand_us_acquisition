"""Evaluate a CSV against saved probe calibration WITHOUT refitting or writing offsets."""
import argparse,csv,io,itertools,json
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'config/phantom_alignment.yaml')
a=parser.parse_args()
cfg=yaml.safe_load(a.config.read_text())['probe_stl_reference']
path=Path(cfg['marker_frames_csv'])
if not path.is_absolute():path=a.config.parent/path
if not path.stem.endswith('_corrected'):raise SystemExit('Expected saved corrected probe marker geometry.')
cad=np.array([[float(r[k+'_meters']) for k in 'xyz'] for r in csv.DictReader(path.open())])
# Viewer uses Rz(yaw) Ry(pitch) Rx(roll).
r=Rotation.from_euler('xyz',cfg['rpy_rad']);expected=r.apply(cad)+cfg['translation_m']
perms=np.array(list(itertools.permutations(range(len(cad)))))
errors=[];rejected=duplicates=0;seen=set()
for row in csv.DictReader(io.StringIO(a.capture.read_text())):
 stamp=(row['mocap_stamp_sec'],row['mocap_stamp_nanosec'])
 if stamp in seen:duplicates+=1;continue
 seen.add(stamp)
 m=json.loads(row['probe_markers_json'])
 if row['probe_rigid_body_name']!='2' or len(m)!=len(cad) or len(set(p['marker_index'] for p in m))!=len(cad):rejected+=1;continue
 xyz=np.array([[p[k] for k in 'xyz'] for p in m]);pos=np.array([float(row['probe_'+k]) for k in 'xyz']);q=np.array([float(row['probe_q'+k]) for k in 'xyzw'])
 if not np.isfinite(np.r_[xyz.ravel(),pos,q]).all() or np.linalg.norm(q)<1e-9:rejected+=1;continue
 local=Rotation.from_quat(q).inv().apply(xyz-pos)
 # Match identities only. Never optimize rotation, translation, or marker positions.
 diffs=local[perms]-expected
 best=np.argmin(np.sum(diffs**2,axis=(1,2)));errors.append(diffs[best]*1000)
if not errors:raise SystemExit('No complete valid probe frames.')
e=np.array(errors);per_marker=np.sqrt(np.mean(np.sum(e*e,axis=2),axis=0))
print('Fixed saved-calibration validation (NO refit; NO files modified)')
print('Calibration:',a.config,'\nMarker geometry:',path)
print(f'Frames: {len(e)} used, {rejected} invalid/incomplete, {duplicates} duplicates.')
print(f'Overall marker RMSE: {np.sqrt(np.mean(np.sum(e*e,axis=2))):.3f} mm')
print('CAD marker | RMSE [mm] | mean residual RB XYZ [mm]')
for i in range(len(cad)):print(f'M{i+1}: {per_marker[i]:.3f} |',np.round(e[:,i].mean(0),3))
print('If this is the training capture, this measures training residuals, not independent validation.')
