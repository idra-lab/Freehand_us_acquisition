"""Compare all probe pair distances in mm; does not modify calibration.
Usage: python3 offline_viewer/scripts/audit_probe_distances.py capture.csv
Requires numpy. Marker identities are solved per frame, independently of RB pose.
"""
import argparse,csv,hashlib,io,itertools,json
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'reports/probe_distances')
a=parser.parse_args()
geometry=Path(__file__).resolve().parents[1]/'assets/probe/palhd3_export/palhd3_frames.csv'
geometry_bytes=geometry.read_bytes(); payload=a.capture.read_bytes()
cr=[r for r in csv.DictReader(io.StringIO(geometry_bytes.decode())) if r['category']=='marker' and r['coordinate_frame']=='local']
cad=np.array([[float(r[k+'_mm']) for k in 'xyz'] for r in cr]); n=len(cad)
assert n==6
perms=np.array(list(itertools.permutations(range(n))))
centered=cad-cad.mean(0)
ordered=[];seen=set();rejected=duplicates=0;mappings={};gaps=[]
for row in csv.DictReader(io.StringIO(payload.decode())):
 stamp=(row['mocap_stamp_sec'],row['mocap_stamp_nanosec'])
 if stamp in seen:duplicates+=1;continue
 seen.add(stamp)
 m=sorted(json.loads(row['probe_markers_json']),key=lambda m:m['marker_index'])
 if len(m)!=n or len(set(x['marker_index'] for x in m))!=n or row['probe_rigid_body_name']!='2':rejected+=1;continue
 xyz=np.array([[p[k] for k in 'xyz'] for p in m])*1000
 if not np.isfinite(xyz).all():rejected+=1;continue
 # All proper rigid fits; translations and rotations cannot affect distances.
 target=xyz[perms];tc=target-target.mean(1,keepdims=True)
 h=np.einsum('ni,pnj->pij',centered,tc)
 u,s,vh=np.linalg.svd(h);d=np.tile(np.eye(3),(len(perms),1,1));d[:,2,2]=np.linalg.det(u@vh)
 rot=u@d@vh;pred=np.einsum('ni,pij->pnj',centered,rot)
 errs=np.sqrt(np.mean(np.sum((pred-tc)**2,axis=2),axis=1));rank=np.argsort(errs);best=rank[0]
 ordered.append(target[best]);key=tuple(m[i]['marker_index'] for i in perms[best]);mappings[key]=mappings.get(key,0)+1
 gaps.append((errs[best],errs[rank[1]]))
if len(ordered)<2:raise SystemExit('Need at least two complete finite distinct observations.')
obs=np.array(ordered);results=[]
for i,j in itertools.combinations(range(n),2):
 dist=np.linalg.norm(obs[:,i]-obs[:,j],axis=1);reference=np.linalg.norm(cad[i]-cad[j])
 results.append(dict(pair=f'M{i+1}-M{j+1}',cad_mm=reference,measured_mean_mm=dist.mean(),difference_mm=dist.mean()-reference,sd_mm=dist.std(ddof=1),minimum_mm=dist.min(),maximum_mm=dist.max()))
results.sort(key=lambda r:abs(r['difference_mm']),reverse=True)
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.with_suffix('.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
lines=['Probe marker-distance audit',f'Capture: {a.capture}',f'Capture SHA256: {hashlib.sha256(payload).hexdigest()}',f'CAD: {geometry}',f'CAD SHA256: {hashlib.sha256(geometry_bytes).hexdigest()}',f'Accepted complete observations: {len(obs)}; invalid: {rejected}; duplicate timestamps: {duplicates}',
 'Units: mm. Difference = measured minus CAD. SD is temporal sample standard deviation, not absolute accuracy.',
 'Identity: all 720 proper rigid fits tested independently on every frame. No calibration or CAD corrections applied.',f'CAD M1..M6 -> streamed IDs and frame counts: {mappings}',f'Median best/second-best rigid RMSE [mm]: {np.median(gaps,axis=0).tolist()}',
 'Pair       CAD       Measured     Difference    SD']
for r in results:lines.append(f"{r['pair']:9} {r['cad_mm']:9.3f} {r['measured_mean_mm']:11.3f} {r['difference_mm']:+12.3f} {r['sd_mm']:8.3f}")
lines+=['','Pair-distance RMSE after excluding each marker (not rigid-fit RMSE):']
for i in range(n):
 rr=[r for r in results if f'M{i+1}' not in r['pair'].split('-')]
 lines.append(f"Without M{i+1}: {np.sqrt(np.mean([r['difference_mm']**2 for r in rr])):.3f} mm; largest remaining discrepancy {max(abs(r['difference_mm']) for r in rr):.3f} mm")
x=np.array([r['cad_mm'] for r in results]);y=np.array([r['measured_mean_mm'] for r in results]);scale=x@y/(x@x)
lines += [f'Best uniform distance scale: {scale:.6f}; remaining pair-distance RMSE: {np.sqrt(np.mean((y-scale*x)**2)):.3f} mm',
 'A mismatch of pair distances cannot be corrected by translating/rotating the whole assembly. Stable bias does not identify its physical cause.']
report='\n'.join(lines)+'\n';a.output.with_suffix('.txt').write_text(report);print(report)
