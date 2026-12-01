"""Offline six-vs-five marker sensitivity at the exported linear-array frame.
Writes diagnostic reports only; never updates calibration or tracking settings.
"""
import argparse,contextlib,csv,hashlib,io,json,runpy,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
a=parser.parse_args();root=Path(__file__).resolve().parents[2]
# Reuse the same fixed-model correspondence/validity rules as the validator.
sys.argv=['validate_probe_calibration.py',str(a.capture)]
with contextlib.redirect_stdout(io.StringIO()):
 v=runpy.run_path(str(Path(__file__).with_name('validate_probe_calibration.py')),run_name='__main__')
expected=v['expected'];observations=expected[None,:,:]+v['e']*.001
asset=root/'offline_viewer/assets/probe/palhd3_export'
frames=json.loads((asset/'palhd3_frames.json').read_text());linear=frames['reference_frames']['linear_array']
footprint=json.loads((asset/'linear_array_footprint.json').read_text())
center=np.array(linear['translation_mm'])*.001
axes=Rotation.from_quat(linear['quaternion_xyzw']).as_matrix()
# Mirror the viewer's optional legacy export transform.
if 'blender_object_transform_at_export' in frames:
 m=np.array(frames['blender_object_transform_at_export']['matrix_world'])
 center=m[:3,:3]@center+m[:3,3]*.001;axes=m[:3,:3]@axes
w=footprint['width_mm']*.001;h=footprint['short_side_mm']*.001
corners=np.array([center+axes@np.array([sx*w/2,0,sz*h/2]) for sx,sz in [(-1,-1),(1,-1),(1,1),(-1,1)]])
r_saved=Rotation.from_euler('xyz',v['cfg']['rpy_rad']);translation=np.array(v['cfg']['translation_m'])
points=r_saved.apply(np.vstack([center,corners]))+translation
plane_axes=r_saved.as_matrix()@axes
keep=[0,1,2,4,5]
def fit(x,y):
 u,s,vh=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)));d=np.eye(3);d[-1,-1]=np.linalg.det(u@vh)
 r=u@d@vh;t=y.mean(0)-x.mean(0)@r
 assert np.linalg.det(r)>.999999
 return r,t
# Verify transform convention independently before applying it to the recording.
test_r=Rotation.from_euler('xyz',[.2,-.4,.6]).as_matrix().T;test_t=np.array([.1,-.2,.3])
rr,tt=fit(expected,expected@test_r+test_t)
assert np.allclose(rr,test_r,atol=1e-10) and np.allclose(tt,test_t,atol=1e-10)
records=[]
for i,obs in enumerate(observations):
 r6,t6=fit(expected,obs);r5,t5=fit(expected[keep],obs[keep])
 p6=points@r6+t6;p5=points@r5+t5
 n6=r6.T@plane_axes[:,1];n5=r5.T@plane_axes[:,1] # X-Z rectangle normal = +/-Y
 normals=np.rad2deg(np.arccos(np.clip(n6@n5,-1,1)))
 distances=np.linalg.norm(p6-p5,axis=1)*1000
 common6=np.sqrt(np.mean(np.sum((expected[keep]@r6+t6-obs[keep])**2,axis=1)))*1000
 common5=np.sqrt(np.mean(np.sum((expected[keep]@r5+t5-obs[keep])**2,axis=1)))*1000
 records.append(dict(accepted_frame=i+1,center_difference_mm=distances[0],corner1_difference_mm=distances[1],corner2_difference_mm=distances[2],corner3_difference_mm=distances[3],corner4_difference_mm=distances[4],max_corner_difference_mm=max(distances[1:]),orientation_difference_deg=Rotation.from_matrix(r6.T@r5).magnitude()*180/np.pi,plane_normal_difference_deg=normals,six_fit_vs_saved_center_mm=np.linalg.norm(p6[0]-points[0])*1000,five_fit_vs_saved_center_mm=np.linalg.norm(p5[0]-points[0])*1000,common_five_residual_six_fit_mm=common6,common_five_residual_five_fit_mm=common5))
out=root/'offline_viewer/reports/transducer_m4_sensitivity';out.parent.mkdir(exist_ok=True)
with out.with_suffix('.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
lines=['Linear-array / yellow-plane sensitivity to excluding CAD M4',f'Source: {a.capture}',f'SHA256: {hashlib.sha256(a.capture.read_bytes()).hexdigest()}',f'Complete accepted frames: {len(records)}',f'Footprint dimensions: {w*1000:.2f} x {h*1000:.2f} mm',
 'Both estimates fit a proper rigid transform per frame to the SAME saved corrected marker geometry.',
 'Five-marker fit excludes CAD M4; correspondence is established from the full observed set.',
 'Distances are between simultaneous estimates, not absolute physical errors or temporal jitter.',
 'Recorded OptiTrack poses are unchanged. This does not simulate Motive with a missing marker.',
 'Metric | median | p95 | maximum']
for key in ['center_difference_mm','max_corner_difference_mm','orientation_difference_deg','plane_normal_difference_deg','six_fit_vs_saved_center_mm','five_fit_vs_saved_center_mm']:
 x=np.array([r[key] for r in records]);lines.append(key+' | '+' | '.join(f'{y:.3f}' for y in np.percentile(x,[50,95,100])))
for key in ['common_five_residual_six_fit_mm','common_five_residual_five_fit_mm']:
 lines.append(key+f' RMS across frames: {np.sqrt(np.mean([r[key]**2 for r in records])):.3f}')
for threshold in [1,2,5]:lines.append(f'Frames with center disagreement > {threshold} mm: {sum(r["center_difference_mm"]>threshold for r in records)}')
lines+=['The common-five residual is minimized by construction in the five-marker fit; a reduction does not prove better transducer accuracy.', 'No calibration, asset, or viewer settings were modified.']
text='\n'.join(lines)+'\n';out.with_suffix('.txt').write_text(text);print(text)
