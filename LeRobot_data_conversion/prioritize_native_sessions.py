"""Finish and publish annotated sessions first, retaining ongoing conversion work."""
from pathlib import Path
import concurrent.futures, hashlib, json, os, shutil, signal, subprocess, sys, time
from migrate_native_sessions import PROJECT, BASE, ROOT, STAGE, BACKUP, LOGS, ENV, annotations

ADOPTED={'session_001_operator_004':223345,'session_001_operator_005':221962,'session_002_operator_002':221963}

def metadata(dest):
 p=dest/'meta/info.json';info=json.loads(p.read_text())
 for key in ('action','observation.state'):
  info['features'][key]['info']=dict(frame='optitrack_world',body_frame='probe_rigid_body',position_unit='m',quaternion_order='xyzw',gripper_value=0,semantics='Probe pose of the next exported row in the same episode' if key=='action' else 'Measured probe pose')
 info['features']['observation.images.ultrasound'].setdefault('info',{})['frame']='us_image_center'
 p.write_text(json.dumps(info,indent=2)+'\n')

def finish(name):
 source=ROOT/name;dest=STAGE/name
 baseline={str(p.relative_to(source)):(p.stat().st_size,p.stat().st_mtime_ns) for p in [source/'meta/info.json',*sorted((source/'data').rglob('*.parquet'))]}
 with (LOGS/(name+'_validation_final.log')).open('w') as log:
  if name in ADOPTED:
   print(name,'WAITING FOR EXISTING CONVERSION',flush=True)
   while (dest/'CONVERSION_INCOMPLETE').exists():
    proc=Path('/proc')/str(ADOPTED[name])/'stat'
    if not proc.exists() or proc.read_text().split(') ')[1].startswith('Z'):
     raise RuntimeError(name+' conversion stopped before completion; original untouched')
    time.sleep(2)
  else:
   print(name,'BUILDING',flush=True)
   subprocess.run([sys.executable,str(PROJECT/'LeRobot_data_conversion/build_native_trial.py'),str(source),str(BASE/name),str(dest)],cwd=PROJECT,env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
  print(name,'SPLITTING INERTIAL FEATURES',flush=True)
  subprocess.run([sys.executable,str(PROJECT/'LeRobot_data_conversion/split_imu_features.py'),str(dest),str(BASE/name)],cwd=PROJECT,env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
  metadata(dest)
  # Refresh annotations before comparison, including user edits during conversion.
  for p in annotations(source):
   target=dest/p.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
  for script,args in [('LeRobot_data_conversion/validate_native_trial.py',[str(source),str(dest),'--report',str(LOGS/(name+'_checks.json'))]),('third_party/open-h-embodiment/scripts/validation/validate_formatting.py',[str(dest),'--verbose'])]:
   print(name,'VALIDATING',script,flush=True)
   subprocess.run([sys.executable,str(PROJECT/script),*args],cwd=PROJECT,env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
 for rel,value in baseline.items():
  p=source/rel
  if (p.stat().st_size,p.stat().st_mtime_ns)!=value:raise RuntimeError('Source changed: '+str(p))
 hashes={}
 for p in annotations(source):
  rel=p.relative_to(source);data=p.read_bytes();target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
  assert data==p.read_bytes()
  hashes[str(rel)]=hashlib.sha256(data).hexdigest()
 BACKUP.mkdir(exist_ok=True)
 if (BACKUP/name).exists():raise FileExistsError(BACKUP/name)
 source.rename(BACKUP/name)
 try:dest.rename(source)
 except BaseException:
  (BACKUP/name).rename(source);raise
 for rel,digest in hashes.items():assert hashlib.sha256((source/rel).read_bytes()).hexdigest()==digest
 result={'annotation_hashes':hashes,'backup':str(BACKUP/name),'validated':True}
 (LOGS/(name+'_published.json')).write_text(json.dumps(result,indent=2)+'\n')
 print(name,'READY IN',source,'ANNOTATIONS PRESERVED',flush=True)
 return name,result

if __name__=='__main__':
 results={}
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for name,result in pool.map(finish,['session_001_operator_005','session_001_operator_004']):results[name]=result
 print('PRIORITY SESSIONS 004 AND 005 READY',flush=True)
 os.kill(ADOPTED['session_002_operator_002'],signal.SIGCONT)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for name,result in pool.map(finish,['session_002_operator_002','session_002_operator_001','session_002_operator_003']):results[name]=result
 (LOGS/'migration_result.json').write_text(json.dumps(results,indent=2)+'\n')
 print('ALL FIVE COMPLETE',flush=True)
