#!/usr/bin/env python3
"""Add source-aligned contact labels to an existing export without re-encoding videos."""
import argparse
import json
from pathlib import Path
import sys
from itertools import zip_longest
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import datasets

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'ros2_ws/src/clarius_ros2/scripts'))
from contact_labels import session_contact, POLICY, summary
from force_source import resolve_force_source
KEY = 'observation.meta.contact'
DOC = '''\n## Contact annotation\n\n`observation.meta.contact` is an automatic offline heuristic: 0 = inferred non-contact, 1 = contact by conservative default, -1 = unknown (invalid/missing force or image assessment). Within each consecutive non-informative image run, the interval from the first to the last frame with valid compensated force magnitude <=1.5 N is labeled 0, including interior force spikes. Above-threshold leading/trailing frames and isolated high-force frames remain 1. Invalid observations break inference. This is not manually verified ground truth. Labels follow the original source frame when resampling repeats a whole bundle. Full/recorded export retains the frames; the clean quality filter is unchanged. Image metrics and rejection reasons are diagnostic, not a second contact label.\n'''

def statistics(values):
    a=np.asarray(values,dtype=np.float64)
    result={k:[float(v)] for k,v in [('min',a.min()),('max',a.max()),('mean',a.mean()),('std',a.std())]}
    result['count']=[len(a)]
    result.update({f'q{q:02d}':[float(np.percentile(a,q))] for q in (1,10,50,90,99)})
    return result

def update(session, root):
    session,root=Path(session),Path(root)
    if (root/'CONVERSION_INCOMPLETE').exists():raise ValueError('Export incomplete')
    labels=session_contact(session,resolve_force_source(session)['directory']/'force_by_frame.csv')
    if not labels:raise ValueError('Missing session quality assessment')
    marker=root/'CONTACT_UPDATE_INCOMPLETE';marker.write_text('Contact update in progress\n')
    episode_values={};total=[]
    for path in sorted((root/'data').rglob('*.parquet')):
        source=pq.ParquetFile(path);features=datasets.Features.from_arrow_schema(source.schema_arrow)
        features[KEY]=datasets.Value('int64')
        fields=[field for field in source.schema_arrow if field.name!=KEY]+[pa.field(KEY,pa.int64())]
        metadata=dict(source.schema_arrow.metadata or {});metadata.update(features.arrow_schema.metadata or {})
        schema=pa.schema(fields,metadata=metadata)
        temp=path.with_suffix('.contact.tmp')
        try:
            with pq.ParquetWriter(temp,schema,compression='snappy') as writer:
                for batch in source.iter_batches(batch_size=64):
                    table=pa.Table.from_batches([batch]);ids=table['observation.meta.source_frame_index'].to_pylist()
                    ids=[int(v[0]) if isinstance(v,list) else int(v) for v in ids]
                    if any(i not in labels for i in ids):raise ValueError('Source frame absent from contact labels')
                    values=[labels[i] for i in ids];total.extend(values)
                    for ep,value in zip(table['episode_index'].to_pylist(),values):episode_values.setdefault(ep,[]).append(value)
                    if KEY in table.column_names:table=table.drop([KEY])
                    table=table.append_column(KEY,pa.array(values,type=pa.int64()))
                    writer.write_table(table.cast(schema),row_group_size=64)
            # Exact comparison of every pre-existing field including image bytes.
            check=pq.ParquetFile(temp);columns=[n for n in source.schema_arrow.names if n!=KEY]
            for a,b in zip_longest(source.iter_batches(batch_size=64,columns=columns),check.iter_batches(batch_size=64,columns=columns)):
                if a is None or b is None or not a.equals(b):raise ValueError('Existing frame data changed')
            check.close();source.close();temp.replace(path)
        finally:
            source.close();temp.unlink(missing_ok=True)
    for path in sorted((root/'meta/episodes').rglob('*.parquet')):
        table=pq.read_table(path);eps=table['episode_index'].to_pylist()
        stats=[statistics(episode_values[e]) for e in eps]
        for k in stats[0]:
            name=f'stats/{KEY}/{k}';values=pa.array([s[k] for s in stats],type=pa.list_(pa.int64() if k=='count' else pa.float64()))
            if name in table.column_names:table=table.set_column(table.column_names.index(name),name,values)
            else:table=table.append_column(name,values)
        temp=path.with_suffix('.contact.tmp');pq.write_table(table,temp);temp.replace(path)
    path=root/'meta/info.json';info=json.loads(path.read_text());info['features'][KEY]={'dtype':'int64','shape':[1],'names':['contact']};path.write_text(json.dumps(info,indent=2)+'\n')
    path=root/'meta/stats.json';stats=json.loads(path.read_text());stats[KEY]=statistics(total);path.write_text(json.dumps(stats,indent=2)+'\n')
    path=root/'meta/conversion_report.json';report=json.loads(path.read_text());report['contact_labeling']=summary(dict(enumerate(total)));path.write_text(json.dumps(report,indent=2)+'\n')
    path=root/'meta/README.md';text=path.read_text();text=text.split('\n## Contact annotation\n')[0];path.write_text(text.rstrip()+'\n'+DOC)
    marker.unlink()
    print(root.name,summary(dict(enumerate(total)))['counts'], 'original columns verified unchanged',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('session',type=Path);parser.add_argument('export',type=Path)
    args=parser.parse_args();update(args.session,args.export)
