#!/usr/bin/env python3
"""Audit the CAD coordinate frames without substituting a lens apex for acoustic centres."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

DTYPE = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3,3)), ('attribute', '<u2')])

def vertices(path):
    with path.open('rb') as stream:
        stream.seek(80)
        count = int.from_bytes(stream.read(4), 'little')
    if path.stat().st_size != 84+50*count:
        raise ValueError(f'Not a binary STL: {path}')
    return np.fromfile(path, dtype=DTYPE, offset=84)['vertices'].reshape(-1,3)

def residual(source, target, rotation, translation):
    tree = cKDTree(target)
    maximum = 0.0
    for start in range(0, len(source), 100000):
        transformed = source[start:start+100000] @ rotation.T + translation
        maximum = max(maximum, float(tree.query(transformed)[0].max()))
    return maximum

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Original external CLARIUS STL file')
    parser.add_argument('--pal', type=Path, default=Path('offline_viewer/assets/probe/pal_mod.stl'))
    parser.add_argument('--cage', type=Path, default=Path('offline_viewer/assets/probe/CAGE_export/palhd3_with_markers_imu.stl'))
    parser.add_argument('--output', type=Path, default=Path('output/imu_geometry/cad_audit.json'))
    args = parser.parse_args()
    source, pal, cage = [vertices(path) for path in (args.source,args.pal,args.cage)]
    # Candidate registration verified against EVERY original Clarius vertex.
    pal_from_cage = np.array([[1,0,0],[0,0,-1],[0,1,0]], dtype=float)
    pal_translation_mm = np.array([0,0,-10], dtype=float)
    cage_axes_from_clarius = np.array([[0,-1,0],[1,0,0],[0,0,1]], dtype=float)
    apex = source[np.argmax(source[:,1])].astype(float)
    report = {
        'files': {name: {'path':str(path.resolve()), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                  for name,path in [('clarius',args.source),('pal_mod',args.pal),('cage',args.cage)]},
        'vertices_checked':len(source),
        'source_to_cage_max_vertex_distance_mm':residual(source,cage,np.eye(3),np.zeros(3)),
        'source_to_pal_max_vertex_distance_mm':residual(source,pal,pal_from_cage,pal_translation_mm),
        'R_pal_from_clarius_mesh':pal_from_cage.tolist(),
        't_pal_from_clarius_mesh_mm':pal_translation_mm.tolist(),
        'R_cage_from_official_clarius_axes':cage_axes_from_clarius.tolist(),
        'R_pal_from_official_clarius_axes':(pal_from_cage@cage_axes_from_clarius).tolist(),
        'imu_offsets_cage_mm':{name:(cage_axes_from_clarius@offset).tolist()
           for name,offset in [('linear',[-107.93,-7.2,6.54]),('phased',[-108.86,-7.2,6.54])]},
        'imu_offsets_pal_mm':{name:(pal_from_cage@cage_axes_from_clarius@offset).tolist()
           for name,offset in [('linear',[-107.93,-7.2,6.54]),('phased',[-108.86,-7.2,6.54])]},
        'axis_evidence': 'Official diagram: X toward imaging head; Z outward on button face. CAD head is +Y and buttons are on +Z; right-handedness fixes Y=-X_CAD. Visual landmark inference, not an acoustic calibration.',
        'surface_apex_cage_mm':apex.tolist(),
        'surface_apex_pal_mm':(pal_from_cage@apex+pal_translation_mm).tolist(),
        'surface_apex_is_acoustic_array_center':False,
        'linear_acoustic_center_mm':None,
        'phased_acoustic_center_mm':None,
        'imu_position_valid':False,
        'blocking_evidence':'External lens/head is present but two internal ceramics and their separate acoustic centres are not labelled in inspected STL/Blender data.',
        'official_axis_reference':'https://github.com/clariusdev/imu/blob/master/blob/axes-v3.png',
        'dual_array_reference':'https://www.accessdata.fda.gov/cdrh_docs/pdf23/K232704.pdf#page=5',
    }
    assert np.linalg.det(cage_axes_from_clarius)==1
    assert np.linalg.det(pal_from_cage)==1
    if max(report['source_to_cage_max_vertex_distance_mm'],report['source_to_pal_max_vertex_distance_mm'])>1e-4:
        raise ValueError('Registration did not pass the all-vertex check')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','axis_evidence')},indent=2))

if __name__=='__main__':
    main()
