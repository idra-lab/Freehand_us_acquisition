#!/usr/bin/env python3
"""Apply the standard exported-row contact policy to an existing export without re-encoding videos."""
import argparse
from collections import defaultdict
import csv
import io
from PIL import Image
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
from export_contact import ExportContact, POLICY, force_class, right_neighbors
from force_source import resolve_force_source
KEY = 'observation.meta.contact'
def statistics(values):
    a=np.asarray(values,dtype=np.float64)
    result={k:[float(v)] for k,v in [('min',a.min()),('max',a.max()),('mean',a.mean()),('std',a.std())]}
    result['count']=[len(a)]
    result.update({f'q{q:02d}':[float(np.percentile(a,q))] for q in (1,10,50,90,99)})
    return result

def update(session, root):
    session,root=Path(session),Path(root)
    if (root/'CONVERSION_INCOMPLETE').exists():raise ValueError('Export incomplete')
    with (resolve_force_source(session)['directory']/'force_by_frame.csv').open() as stream:
        forces = {int(r['frame_index']): r for r in csv.DictReader(stream)}
    stamp_to_index = None
    paths = sorted((root/'data').rglob('*.parquet'))
    classes = defaultdict(list)
    for path in paths:
        with pq.ParquetFile(path) as source:
            names = source.schema_arrow.names
            if 'observation.meta.source_frame_index' in names:
                ids = source.read(columns=['observation.meta.source_frame_index']).column(0).to_pylist()
                ids = [int(v[0]) if isinstance(v, list) else int(v) for v in ids]
            else:
                if stamp_to_index is None:
                    with (session/'synchronization/frame_time_mapping.csv').open() as stream:
                        stamp_to_index = {int(r['callback_entry_ros_timestamp_ns']): int(r['frame_index'])
                                          for r in csv.DictReader(stream)}
                stamps = source.read(columns=['observation.meta.host_stamp_ns']).column(0).to_pylist()
                ids = [stamp_to_index[t] for t in stamps]
            episodes = source.read(columns=['episode_index']).column(0).to_pylist()
            for ep, idx in zip(episodes, ids):
                classes[ep].append(force_class(forces.get(idx, {})))
    neighbors = {ep: right_neighbors(values) for ep, values in classes.items()}
    tracker = None
    previous_episode = None
    marker=root/'CONTACT_UPDATE_INCOMPLETE';marker.write_text('Contact update in progress\n')
    episode_values=defaultdict(list);total=[]
    for path in paths:
        source = pq.ParquetFile(path)
        schema = source.schema_arrow
        if KEY not in schema.names:
            features = datasets.Features.from_arrow_schema(schema)
            features[KEY] = datasets.Value('int64')
            metadata = dict(schema.metadata or {})
            metadata.update(features.arrow_schema.metadata or {})
            schema = schema.append(pa.field(KEY, pa.int64())).with_metadata(metadata)
        temp=path.with_suffix('.contact.tmp')
        try:
            with pq.ParquetWriter(temp,schema,compression='snappy') as writer:
                for group in range(source.num_row_groups):
                    table = source.read_row_group(group)
                    if 'observation.meta.source_frame_index' in table.column_names:
                        ids = table['observation.meta.source_frame_index'].to_pylist()
                        ids = [int(v[0]) if isinstance(v, list) else int(v) for v in ids]
                    else:
                        ids = [stamp_to_index[t] for t in table['observation.meta.host_stamp_ns'].to_pylist()]
                    values = []
                    for row, (ep, index) in enumerate(zip(table['episode_index'].to_pylist(), ids)):
                        if ep != previous_episode:
                            tracker = ExportContact()
                            previous_episode = ep
                        image = table['observation.images.ultrasound'][row].as_py()
                        with Image.open(io.BytesIO(image['bytes'])) as pixels:
                            label = tracker.label(forces.get(index, {}), pixels,
                                                  neighbors[ep].get(len(episode_values[ep]), -1))
                        values.append(label)
                        episode_values[ep].append(label)
                    total.extend(values)
                    array = pa.array(values, type=pa.int64())
                    if KEY in table.column_names:
                        table = table.set_column(table.column_names.index(KEY), schema.field(KEY), array)
                    else:
                        table = table.append_column(schema.field(KEY), array)
                    writer.write_table(table.cast(schema), row_group_size=len(table))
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
    counts = {str(v): total.count(v) for v in (-1, 0, 1)}
    path = root/'meta/conversion_report.json'
    if path.exists():
        report = json.loads(path.read_text())
        report['contact_labeling'] = {'policy': POLICY, 'counts': counts}
        path.write_text(json.dumps(report, indent=2)+'\n')
    marker.unlink()
    print(root.name,counts, 'original columns verified unchanged',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('session',type=Path);parser.add_argument('export',type=Path)
    args=parser.parse_args();update(args.session,args.export)
