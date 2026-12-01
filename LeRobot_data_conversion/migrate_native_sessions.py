"""Stage and validate all five exports; preserve annotations and back up originals."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed

PROJECT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True,help='Directory containing acquisition sessions and LeRobot_us_dataset')
BASE=parser.parse_args().root.expanduser().resolve()
ROOT=BASE/'LeRobot_us_dataset'
STAGE=BASE/'LeRobot_us_dataset_staging_20261127'
BACKUP=BASE/'LeRobot_us_dataset_backup_20261127'
LOGS=PROJECT/'output/native_migration_checks'
SESSIONS=['session_002_operator_002','session_001_operator_005','session_001_operator_004','session_002_operator_001','session_002_operator_003']
ENV={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','HF_HOME':'/tmp/native-migration-hf','HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'}

def annotations(root):
 return [p for p in root.rglob('*') if p.is_file() and ('annot' in p.name.lower() or 'label' in p.name.lower())]

def run(name):
 source=ROOT/name;dest=STAGE/name;log=LOGS/(name+'.log')
 baseline={str(p.relative_to(source)):(p.stat().st_size,p.stat().st_mtime_ns) for p in [source/'meta/info.json',*sorted((source/'data').rglob('*.parquet'))]}
 commands=[[sys.executable,str(PROJECT/'LeRobot_data_conversion/build_native_trial.py'),str(source),str(BASE/name),str(dest)]]
 if name=='session_002_operator_002' and Path('/tmp/session002_tf.json').is_file():commands[0]+=['--tf-json','/tmp/session002_tf.json']
 commands.append([sys.executable,str(PROJECT/'LeRobot_data_conversion/validate_native_trial.py'),str(source),str(dest),'--report',str(LOGS/(name+'_checks.json'))])
 commands.append([sys.executable,str(PROJECT/'third_party/open-h-embodiment/scripts/validation/validate_formatting.py'),str(dest),'--verbose'])
 with log.open('w') as stream:
  for step,command in enumerate(commands):
   print(name,'step',step+1,flush=True);stream.write('STEP '+str(step+1)+'\n');stream.flush()
   subprocess.run(command,cwd=PROJECT,env=ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
 print(name,'VALIDATED',flush=True)
 return name,baseline

if __name__=='__main__':
 LOGS.mkdir(exist_ok=True,parents=True)
 if STAGE.exists() or BACKUP.exists():raise FileExistsError('Existing migration stage/backup; inspect before resuming')
 STAGE.mkdir()
 completed={}
 with ThreadPoolExecutor(max_workers=2) as executor:
  pending={executor.submit(run,n):n for n in SESSIONS}
  for future in as_completed(pending):
   name,baseline=future.result();completed[name]=baseline
 # Publish only after all five pass. No original is deleted.
 for name,baseline in completed.items():
  source=ROOT/name
  for relative,value in baseline.items():
   p=source/relative
   if (p.stat().st_size,p.stat().st_mtime_ns)!=value:raise RuntimeError('Source data changed during conversion: '+str(p))
 BACKUP.mkdir()
 result={}
 for name in SESSIONS:
  source=ROOT/name;dest=STAGE/name
  hashes={}
  for p in annotations(source):
   rel=p.relative_to(source);target=dest/rel;target.parent.mkdir(exist_ok=True,parents=True)
   # Capture the latest annotations, including edits made during conversion.
   data=p.read_bytes();target.write_bytes(data);assert p.read_bytes()==data
   hashes[str(rel)]=hashlib.sha256(data).hexdigest()
  source.rename(BACKUP/name)
  try:dest.rename(source)
  except BaseException:
   (BACKUP/name).rename(source);raise
  for relative,digest in hashes.items():assert hashlib.sha256((source/relative).read_bytes()).hexdigest()==digest
  result[name]={'annotation_hashes':hashes,'backup':str(BACKUP/name),'validated':True}
  print(name,'PUBLISHED, annotations preserved',flush=True)
 (LOGS/'migration_result.json').write_text(json.dumps(result,indent=2)+'\n')
 print('ALL FIVE COMPLETE',flush=True)
