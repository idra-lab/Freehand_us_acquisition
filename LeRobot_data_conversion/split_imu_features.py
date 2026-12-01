"""Update an unpublished staging export with split inertial streams."""
from pathlib import Path
import argparse,json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.feature_utils import get_hf_features_from_features
from lerobot.datasets.compute_stats import get_feature_stats
from imu_features import configuration,features,convert,PREFIX


def split(dest,acquisition):
 info=json.loads((dest/'meta/info.json').read_text())
 if PREFIX+'imu' not in info['features']:
  assert PREFIX+'magnetometer' in info['features'];return
 transforms=configuration(acquisition);new=features(transforms)
 info['features'].pop(PREFIX+'imu');info['features'].update(new)
 for feature in info['features'].values():feature['shape']=tuple(feature['shape'])
 schema=get_hf_features_from_features(info['features']).arrow_schema
 values={k:[] for k in new};episode_ids=[]
 for path in sorted((dest/'data').rglob('*.parquet')):
  target=path.with_suffix('.imu-staging')
  with pq.ParquetWriter(target,schema,compression='snappy') as writer:
   for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
    rows=[]
    for row in batch.to_pylist():
     episode_ids.append(row['episode_index'])
     updates=convert(row,transforms)
     # Preserve magnitude and quaternion; valid zeros remain zeros.
     old=np.asarray(row.pop(PREFIX+'imu'))
     assert np.allclose(np.linalg.norm(updates[PREFIX+'imu_accel_gyro'][:3]),np.linalg.norm(old[:3]))
     assert np.allclose(np.linalg.norm(updates[PREFIX+'imu_accel_gyro'][3:]),np.linalg.norm(old[3:6]))
     assert np.allclose(np.linalg.norm(updates[PREFIX+'magnetometer']),np.linalg.norm(old[6:9]))
     assert updates[PREFIX+'imu_orientation']==old[9:13].tolist()
     row.update(updates);rows.append(row)
     for key,value in updates.items():values[key].append(value)
    writer.write_table(pa.Table.from_pylist(rows,schema=schema))
  target.replace(path)
 stats=json.loads((dest/'meta/stats.json').read_text());stats.pop(PREFIX+'imu')
 for key,value in values.items():stats[key]={k:v.tolist() for k,v in get_feature_stats(np.array(value),axis=0,keepdims=False).items()}
 for path in (dest/'meta/episodes').rglob('*.parquet'):
  rows=[]
  for original in pq.read_table(path).to_pylist():
   row={k:v for k,v in original.items() if not k.startswith('stats/'+PREFIX+'imu/')}
   mask=np.array(episode_ids)==row['episode_index']
   for key in new:
    for stat,value in get_feature_stats(np.array(values[key])[mask],axis=0,keepdims=False).items():row[f'stats/{key}/{stat}']=value.tolist()
   rows.append(row)
  pq.write_table(pa.Table.from_pylist(rows),path)
 (dest/'meta/info.json').write_text(json.dumps(info,indent=2)+'\n')
 (dest/'meta/stats.json').write_text(json.dumps(stats,indent=2)+'\n')
 print('IMU streams split and rotated using session CAD geometry:',dest,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('acquisition',type=Path);a=p.parse_args();split(a.dataset,a.acquisition)
