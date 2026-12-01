#!/usr/bin/env python3
"""Derive mounting.STL -> probe CAD from the inspected PAL_FINAL BOTA reference."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/'offline_viewer/assets/probe/palhd3_export'
reference_path=ASSETS/'bota_alignment/reference.json'
reference=json.loads(reference_path.read_text())
frames=json.loads((ASSETS/'palhd3_frames.json').read_text())
probe=np.array(frames['source_probe_world_matrix_blender_units'])
if not np.allclose(probe,np.array(reference['probe_world']),atol=1e-6,rtol=0):
    raise ValueError('Reference probe transform differs from exported PAL_FINAL assets')
reference_vertices=np.array(reference['bota_vertices'])
stl=ROOT/'offline_viewer/assets/bota/BFT_SENS_M8/mounting.STL'
with stl.open('rb') as stream:
    stream.seek(84)
    vertices=np.fromfile(stream,dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]))['v'].reshape(-1,3).astype(float)*1000
# Native +Z points toward the probe; the connector at native +Y matches
# reference -Y. Both flange planes constrain Z translation (no surface fit).
reference_T_mount=np.diag([1.,-1.,-1.,1.])
reference_T_mount[2,3]=reference_vertices[:,2].min()+vertices[:,2].max()
placed=vertices@reference_T_mount[:3,:3].T+reference_T_mount[:3,3]
assert np.allclose([placed[:,2].min(),placed[:,2].max()],
                   [reference_vertices[:,2].min(),reference_vertices[:,2].max()],atol=1e-4)
transform=np.linalg.inv(probe)@np.array(reference['bota_world'])@reference_T_mount
translation=transform[:3,3]*.001
quaternion=Rotation.from_matrix(transform[:3,:3]).as_quat()
result={
    'schema_version':1,
    'convention':'probe_cad_T_mounting_stl; translation in metres; quaternion xyzw',
    'source_blend':reference['source_blend'],
    'source_object':'bota',
    'probe_mesh_frame':'palhd3_local',
    'mounting_stl_sha256':hashlib.sha256(stl.read_bytes()).hexdigest(),
    'translation_m':translation.tolist(),
    'quaternion_xyzw':quaternion.tolist(),
    'reference_flange_z_mm':[float(reference_vertices[:,2].min()),float(reference_vertices[:,2].max())],
    'reference_T_mounting_mm':reference_T_mount.tolist(),
    'note':'PAL_FINAL reference flange planes and connector direction; compose with the session CAD-to-probe rigid-body transform. Visual CAD placement only; recorded force calibration is separate.'
}
(ASSETS/'bota_mount.yaml').write_text(yaml.safe_dump(result,sort_keys=False))
print(yaml.safe_dump(result,sort_keys=False))
