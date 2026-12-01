"""Lossless auxiliary point-cloud export; never synthesize or re-associate clouds."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def read_cloud(path):
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as cloud:
            xyz, rgb = cloud['xyz'], cloud['rgb'] if 'rgb' in cloud.files else None
    elif path.suffix == '.ply':
        with path.open('rb') as stream:
            header=[]
            for _ in range(40):
                line=stream.readline().decode('ascii').strip();header.append(line)
                if line=='end_header': break
            properties=[x for x in header if x.startswith('property ')]
            expected=['property float x','property float y','property float z',
                      'property uchar red','property uchar green','property uchar blue']
            elements=[x for x in header if x.startswith('element ')]
            if header[0]!='ply' or 'format binary_little_endian 1.0' not in header or header[-1]!='end_header' or properties not in (expected,expected[:3]) or len(elements)!=1 or not elements[0].startswith('element vertex '):
                raise ValueError(f'Unsupported point-cloud PLY schema: {path}')
            count=int(elements[0].split()[-1])
            if not 0<=count<=10_000_000: raise ValueError('Invalid point count')
            colored=len(properties)==6
            stride=15 if colored else 12
            raw=stream.read(count*stride+1)
            if len(raw)!=count*stride: raise ValueError(f'Truncated/oversized PLY: {path}')
            values=np.frombuffer(raw,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))] if colored else [('xyz','<f4',(3,))])
            xyz,rgb=values['xyz'],values['rgb'] if colored else None
    else:
        raise ValueError(f'Unsupported point-cloud file: {path}')
    if xyz.dtype!=np.dtype('<f4') or (rgb is not None and rgb.dtype!=np.uint8) or xyz.ndim!=2 or xyz.shape[1]!=3 or (rgb is not None and rgb.shape!=xyz.shape) or len(xyz)>10_000_000:
        raise ValueError(f'Invalid xyz/rgb point-cloud arrays: {path}')
    if not np.isfinite(xyz).all(): raise ValueError(f'Nonfinite cloud coordinates: {path}')
    return xyz,rgb


class PointCloudExporter:
    def __init__(self, session, output, camera_frames, mode='auto'):
        self.session=Path(session).resolve();self.output=Path(output)
        self.frames=camera_frames;self.mode=mode;self.sources={};self.exported={};self.missing=0
        if mode=='off':return
        for relative in ('synchronization/pointcloud_by_frame.csv','realsense/pointclouds/all_frames.csv'):
            path=self.session/relative
            if not path.exists():continue
            with path.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    if row.get('pointcloud_valid','1')!='1' or not row.get('path'):continue
                    cam=row['camera']
                    if cam not in camera_frames:continue
                    key=(cam,int(row['depth_index']),int(row['color_index']))
                    source=(self.session/row['path']).resolve()
                    if not source.is_relative_to(self.session):raise ValueError('Point-cloud path escapes session')
                    if key in self.sources and self.sources[key]['path']!=source:
                        raise ValueError(f'Conflicting cloud paths for {key}')
                    frame_id=row.get('frame_id') or camera_frames[cam]
                    if camera_frames[cam] and frame_id!=camera_frames[cam]:
                        raise ValueError(f'Point-cloud coordinate frame mismatch: {key}')
                    self.sources[key]=dict(path=source,frame_id=frame_id,
                        point_count=int(row['point_count']) if row.get('point_count') else None)

    def add(self, camera, depth_index, color_index):
        key=(camera,depth_index,color_index)
        if key in self.exported:return self.exported[key]
        if self.mode=='off':return None
        source=self.sources.get(key)
        if source is None:
            self.missing+=1
            if self.mode=='required':raise ValueError(f'No saved point cloud for camera/depth/RGB pair {key}')
            return None
        path=source['path']
        if not path.is_file():
            self.missing+=1
            if self.mode=='required':
                raise FileNotFoundError(f'Point-cloud manifest references missing file: {path}')
            return None
        xyz,rgb=read_cloud(path)
        if source['point_count'] is not None and len(xyz)!=source['point_count']:
            raise ValueError(f'Point count disagrees with manifest: {path}')
        relative=Path('pointclouds')/camera/f'depth_{depth_index:08d}_color_{color_index:08d}.npz'
        target=self.output/relative;target.parent.mkdir(parents=True,exist_ok=True)
        # Re-encode even NPZ input to guarantee compressed, non-pickle output.
        with target.open('wb') as stream:
            np.savez_compressed(stream,xyz=np.ascontiguousarray(xyz))
        entry=dict(index=len(self.exported),path=str(relative),camera=camera,
            depth_index=depth_index,color_index=color_index,point_count=len(xyz),
            coordinate_frame=source['frame_id'],units='m',source_path=str(path.relative_to(self.session)),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        self.exported[key]=entry
        return entry

    def finalize(self):
        folder=self.output/'meta';folder.mkdir(exist_ok=True)
        report=dict(schema_version=1,storage='auxiliary compressed NPZ; not a standard LeRobot tensor feature',
            arrays={'xyz':'Nx3 float32 metres in camera depth optical frame'},
            mode=self.mode,missing_frame_clouds=self.missing,clouds=list(self.exported.values()))
        (folder/'pointclouds.json').write_text(json.dumps(report,indent=2)+'\n')
        return len(self.exported)
