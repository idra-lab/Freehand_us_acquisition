#!/usr/bin/env python3
"""Save a 20 Hz sample-and-hold view of a recording, preserving all source frames."""
import argparse
import csv
import json
from pathlib import Path


def resample(rows, fps=20):
    if fps != 20:
        raise ValueError('Only the 20 fps acquisition view is supported')
    ordered = sorted((r for r in rows if int(r['association_timestamp_ns']) > 0),
                     key=lambda r: int(r['association_timestamp_ns']))
    if not ordered:
        raise ValueError('No timestamped ultrasound frames')
    start = int(ordered[0]['association_timestamp_ns'])
    end = int(ordered[-1]['association_timestamp_ns'])
    source = 0
    previous = None
    result = []
    for index, timestamp in enumerate(range(start, end + 1, 50_000_000)):
        while source+1 < len(ordered) and int(ordered[source+1]['association_timestamp_ns']) <= timestamp:
            source += 1
        row = ordered[source]
        frame = int(row['frame_index'])
        result.append(dict(output_index=index, source_frame_index=frame,
                           timestamp_ns=timestamp,
                           source_timestamp_ns=int(row['association_timestamp_ns']),
                           source_age_ms=(timestamp-int(row['association_timestamp_ns']))/1e6,
                           is_duplicate=int(frame == previous)))
        previous = frame
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    parser.add_argument('--fixed-fps',action='store_true',help='Explicitly request the 20 fps derived view (also the default for this utility)')
    args=parser.parse_args(argv)
    session=args.session.resolve()
    with (session/'synchronization/frame_time_mapping.csv').open() as stream:
        source=list(csv.DictReader(stream))
    output=resample(source)
    with (session/'clarius/processed/frame_metadata.csv').open() as stream:
        reader=csv.DictReader(stream);fields=list(reader.fieldnames)
        metadata={int(row['frame_index']):row for row in reader}
    folder=session/'clarius/fixed_fps_20';folder.mkdir(parents=True,exist_ok=True)
    manifest=session/'synchronization/fixed_fps_20.csv'
    for path, rows, columns in ((manifest,output,list(output[0])),):
        temp=path.with_suffix('.csv.tmp')
        with temp.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
        temp.replace(path)
    derived=[]
    for entry in output:
        row=dict(metadata[entry['source_frame_index']])
        row.update(source_frame_index=entry['source_frame_index'],
                   source_clarius_timestamp_ns=row.get('clarius_timestamp_ns',''),
                   output_timestamp_ns=entry['timestamp_ns'],
                   is_duplicate=entry['is_duplicate'],frame_index=entry['output_index'],fps=20)
        derived.append(row)
    fields += ['source_frame_index','source_clarius_timestamp_ns','output_timestamp_ns','is_duplicate']
    with (folder/'frame_metadata.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(derived)
    summary=dict(fps=20,method='hold last acquired frame; never use future frames',
                 source_frames=len(source),output_frames=len(output),
                 duplicate_frames=sum(r['is_duplicate'] for r in output),
                 originals_preserved=True,source_metadata='clarius/processed/frame_metadata.csv',
                 note='Derived delivery timeline, not hardware synchronization. Source acquisition timestamps and images are unchanged.')
    (folder/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Saved {len(output)} frames at 20 fps ({summary["duplicate_frames"]} copies); all {len(source)} originals preserved')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
