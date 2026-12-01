"""Remove auxiliary cloud files/features, preserving all retained Parquet values."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys,os
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True,help='LeRobot export directory containing session folders')
ROOT=parser.parse_args().root.expanduser().resolve()
LOGS=PROJECT/'output/native_migration_checks/no_precomputed_clouds'
NAMES=['session_001_operator_004','session_001_operator_005','session_002_operator_001','session_002_operator_002','session_002_operator_003']

def rewrite(source,target,drop):
 p=pq.ParquetFile(source);names=[n for n in p.schema_arrow.names if n not in drop]
 meta=dict(p.schema_arrow.metadata or {})
 if b'huggingface' in meta:
  hf=json.loads(meta[b'huggingface'])
  for key in drop:hf.get('info',{}).get('features',{}).pop(key,None)
  meta[b'huggingface']=json.dumps(hf).encode()
 schema=pa.schema([p.schema_arrow.field(n) for n in names],metadata=meta)
 target.parent.mkdir(parents=True,exist_ok=True)
 with pq.ParquetWriter(target,schema,compression='snappy') as writer:
  for batch in p.iter_batches(batch_size=16,columns=names):
   writer.write_table(pa.Table.from_batches([batch]).replace_schema_metadata(meta))
 q=pq.ParquetFile(target);assert q.metadata.num_rows==p.metadata.num_rows
 for a,b in zip(p.iter_batches(batch_size=16,columns=names),q.iter_batches(batch_size=16)):
  assert a.equals(b,check_metadata=False),source

def process(name):
 folder=ROOT/name;work=ROOT.parent/'LeRobot_without_clouds_work'/name
 if work.exists():raise FileExistsError(work)
 cloud=folder/'pointclouds';assert cloud.is_dir() and not cloud.is_symlink()
 before_bytes=sum(p.stat().st_size for p in cloud.rglob('*') if p.is_file())
 protected={p:p.read_bytes() for p in folder.rglob('*') if p.is_file() and (p.name=='README.md' or 'annot' in p.name.lower())}
 info=json.loads((folder/'meta/info.json').read_text());drop={k for k in info['features'] if '_pointcloud_' in k}
 assert drop
 for cam in ('d415','d435'):
  assert f'observation.images.{cam}_depth' in info['features']
  assert f'observation.meta.world_from_{cam}_depth' in info['features']
 for key in drop:info['features'].pop(key)
 stats=json.loads((folder/'meta/stats.json').read_text())
 for key in drop:stats.pop(key,None)
 print(name,'preparing Parquet without cloud availability fields',flush=True)
 for p in sorted((folder/'data').rglob('*.parquet')):rewrite(p,work/'new'/p.relative_to(folder),drop)
 for p in sorted((folder/'meta/episodes').rglob('*.parquet')):
  columns=pq.ParquetFile(p).schema_arrow.names
  remove={c for c in columns if any(c.startswith('stats/'+key+'/') for key in drop)}
  rewrite(p,work/'new'/p.relative_to(folder),remove)
 for key,value in [('info',info),('stats',stats)]:
  p=work/'new/meta'/f'{key}.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2)+'\n')
 changed=[]
 try:
  for p in sorted((work/'new').rglob('*')):
   if not p.is_file():continue
   rel=p.relative_to(work/'new');original=folder/rel;backup=work/'old'/rel;backup.parent.mkdir(parents=True,exist_ok=True)
   original.rename(backup)
   try:p.rename(original)
   except BaseException:backup.rename(original);raise
   changed.append(rel)
  shutil.copy2(PROJECT/'LeRobot_data_conversion/pointcloud_reconstruction.md',folder/'POINTCLOUDS.md')
  shutil.copy2(PROJECT/'LeRobot_data_conversion/generate_pointclouds.py',folder/'generate_pointclouds.py')
  log=LOGS/(name+'_official.log')
  with log.open('w') as stream:
   subprocess.run([sys.executable,str(PROJECT/'third_party/open-h-embodiment/scripts/validation/validate_formatting.py'),str(folder),'--verbose'],stdout=stream,stderr=subprocess.STDOUT,check=True,env={**os.environ,'HF_HOME':'/tmp/openh-no-clouds','HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'})
  for path,data in protected.items():assert path.read_bytes()==data,path
 except BaseException:
  for rel in reversed(changed):
   original=folder/rel;original.unlink();(work/'old'/rel).rename(original)
  raise
 # All retained values and official validation have passed; delete only auxiliary clouds.
 shutil.rmtree(cloud)
 shutil.rmtree(work)
 result={'cloud_bytes_removed':before_bytes,'dropped_features':sorted(drop),'remaining_dataset_bytes':sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()),'retained_data_equal':True,'annotations_and_readme_unchanged':True,'official_validation_passed':True}
 (LOGS/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
 print(name,'DONE',json.dumps(result),flush=True)
 return result

if __name__=='__main__':
 LOGS.mkdir(parents=True,exist_ok=True)
 result={name:process(name) for name in NAMES}
 (LOGS/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 print('ALL FIVE COMPLETE',flush=True)
