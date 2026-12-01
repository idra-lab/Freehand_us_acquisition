"""Remove RGB with recoverable ZIP-directory edits, retaining exact compressed XYZ bytes."""
import copy,hashlib,json,os,zipfile,io,struct
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

def strip_copy(path):
    before=path.stat().st_size
    temp=path.with_suffix('.xyz-only.tmp')
    with zipfile.ZipFile(path) as source:
        names=source.namelist()
        if names==['xyz.npy']:return before,before,False
        if set(names)!={'xyz.npy','rgb.npy'}:raise ValueError(f'Unexpected cloud entries: {path}: {names}')
        item=source.getinfo('xyz.npy')
        # Copy the whole local record, including any ZIP64 extra/data descriptor.
        stop=min([i.header_offset for i in source.infolist() if i.header_offset>item.header_offset]+[source.start_dir])
        with path.open('rb') as raw:
            raw.seek(item.header_offset);payload=raw.read(stop-item.header_offset)
        if len(payload)!=stop-item.header_offset:raise IOError(f'Truncated file: {path}')
        original_crc,original_size=item.CRC,item.file_size
    try:
        with zipfile.ZipFile(temp,'w',allowZip64=True) as target:
            entry=copy.copy(item);entry.header_offset=0
            target.fp.write(payload)
            target.filelist.append(entry);target.NameToInfo[entry.filename]=entry
            target.start_dir=target.fp.tell()
        with zipfile.ZipFile(temp) as check:
            assert check.namelist()==['xyz.npy']
            saved=check.getinfo('xyz.npy')
            assert (saved.CRC,saved.file_size)==(original_crc,original_size)
            end=check.start_dir
        with temp.open('rb') as stream:
            assert hashlib.sha256(stream.read(end)).digest()==hashlib.sha256(payload).digest()
        os.chmod(temp,path.stat().st_mode & 0o777)
        after=temp.stat().st_size
        temp.replace(path)
        return before,after,True
    except BaseException:
        temp.unlink(missing_ok=True);raise

class OffsetBuffer(io.BytesIO):
    def __init__(self,base):super().__init__();self.base=base
    def tell(self):return self.base+super().tell()
    def seek(self,offset,whence=0):
        return self.base+super().seek(offset-self.base if whence==0 else offset,whence)

def strip(path):
    journal=path.with_suffix('.xyz-only-recovery')
    # Replaying only the new ZIP directory never touches the XYZ local record.
    if journal.exists():
        data=journal.read_bytes();offset=struct.unpack('<Q',data[:8])[0]
        with path.open('r+b') as stream:
            stream.seek(offset);stream.write(data[8:]);stream.truncate()
        journal.unlink()
    before=path.stat().st_size
    with zipfile.ZipFile(path) as source:
        if source.namelist()==['xyz.npy']:return before,before,False
        if source.namelist()!=['xyz.npy','rgb.npy']:return strip_copy(path)
        item=copy.copy(source.getinfo('xyz.npy'))
        stop=source.getinfo('rgb.npy').header_offset
        if item.header_offset!=0:raise ValueError('Unexpected XYZ offset')
        # Confirm the write boundary is beyond the entire compressed XYZ payload.
        with path.open('rb') as stream:
            header=stream.read(30)
        fields=struct.unpack('<4s5H3I2H',header)
        assert fields[0]==b'PK\x03\x04'
        assert 30+fields[-2]+fields[-1]+item.compress_size<=stop
    buffer=OffsetBuffer(stop)
    with zipfile.ZipFile(buffer,'w',allowZip64=True) as archive:
        archive.filelist.append(item);archive.NameToInfo[item.filename]=item
    tail=buffer.getvalue()
    temporary=journal.with_suffix('.pending')
    temporary.write_bytes(struct.pack('<Q',stop)+tail);temporary.replace(journal)
    with path.open('r+b') as stream:
        stream.seek(stop);stream.write(tail);stream.truncate()
    with zipfile.ZipFile(path) as check:
        assert check.namelist()==['xyz.npy']
        new=check.getinfo('xyz.npy')
        assert (new.CRC,new.file_size,new.compress_size,new.header_offset)==(item.CRC,item.file_size,item.compress_size,item.header_offset)
    journal.unlink()
    return before,path.stat().st_size,True

def migrate(root,report,baseline=None,names=None):
    results=json.loads(report.read_text()) if report.exists() else {}
    for folder in sorted(root.glob('session_*')):
        if not folder.is_dir() or (names and folder.name not in names):continue
        index=folder/'pointclouds/index.json'
        if not index.exists():raise FileNotFoundError(index)
        original_index=json.loads(index.read_text())
        annotation=folder/'meta/lerobot_annotations.json'
        annotation_before=annotation.read_bytes() if annotation.exists() else None
        files=sorted((folder/'pointclouds').rglob('*.npz'))
        # Independently decode sampled XYZ before and after editing.
        sample={p:np.load(p,allow_pickle=False)['xyz'] for p in files[::max(1,len(files)//10)]}
        before=after=changed=0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,(a,b,c) in enumerate(pool.map(strip,files),1):
                before+=a;after+=b;changed+=c
                if i%1000==0:print(folder.name,i,'/',len(files),flush=True)
        for p,xyz in sample.items():
            with np.load(p,allow_pickle=False) as cloud:
                assert cloud.files==['xyz'] and np.array_equal(cloud['xyz'],xyz)
        updated=dict(original_index)
        updated['convention']=updated['convention'].replace('RGB uint8;','XYZ only, no RGB;')
        index_tmp=index.with_suffix('.json.tmp');index_tmp.write_text(json.dumps(updated,indent=2)+'\n');index_tmp.replace(index)
        assert json.loads(index.read_text())['frames']==original_index['frames']
        if annotation_before is not None:assert annotation.read_bytes()==annotation_before
        if baseline:before=baseline[folder.name]
        results[folder.name]={'files':len(files),'modified':changed,'before_bytes':before,'after_bytes':after,'saved_bytes':before-after,'xyz_compressed_bytes_identical':True,'sampled_xyz_arrays_identical':len(sample),'index_timeline_unchanged':True,'annotations_unchanged':True}
        report.write_text(json.dumps(results,indent=2)+'\n')
        print(folder.name,results[folder.name],flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--report',type=Path,required=True);p.add_argument('--baseline',type=Path);p.add_argument('--sessions',nargs='+');a=p.parse_args();migrate(a.root,a.report,json.loads(a.baseline.read_text()) if a.baseline else None,a.sessions)
