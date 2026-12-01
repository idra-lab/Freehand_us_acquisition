"""Add operator-confirmed probe metadata and MP4 viewing copies to a completed export."""
import argparse
import json
from pathlib import Path

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm
from ultrasound_video import VIDEO_COPY_DESCRIPTION, write_ultrasound_videos


def update(root, probe_type):
    root = Path(root)
    if (root/'CONVERSION_INCOMPLETE').exists():
        raise ValueError('Finish conversion before updating the dataset')
    if any((root/'videos/observation.images.ultrasound').glob('*.mp4')):
        raise ValueError('Ultrasound video copies already exist; refusing to overwrite')
    marker = root/'METADATA_UPDATE_INCOMPLETE'
    marker.write_text('Probe metadata/video update in progress; do not use until complete.\n')
    key = 'observation.meta.probe_type'
    for file in tqdm(sorted((root/'data').rglob('*.parquet')), desc='Probe metadata', unit='file'):
        table = pq.read_table(file)
        values = pa.array([probe_type] * len(table))
        if key in table.column_names:
            table = table.set_column(table.column_names.index(key), key, values)
        else:
            table = table.append_column(key, values)
        features = datasets.Features.from_arrow_schema(table.schema)
        features[key] = datasets.Value('string')
        table = table.replace_schema_metadata(features.arrow_schema.metadata)
        temporary = file.with_suffix('.parquet.tmp')
        pq.write_table(table, temporary, compression='snappy')
        temporary.replace(file)
    info_path = root/'meta/info.json'
    info = json.loads(info_path.read_text())
    info['features'][key] = dict(dtype='string', shape=[1], names=None)
    info_path.write_text(json.dumps(info, indent=2))
    report_path = root/'meta/conversion_report.json'
    report = json.loads(report_path.read_text())
    report.update(probe_type=probe_type, probe_type_source='operator-confirmed update',
                  ultrasound_video_copy=VIDEO_COPY_DESCRIPTION)
    write_ultrasound_videos(root)
    report_path.write_text(json.dumps(report, indent=2))
    if (root/'meta/acquisition_metadata.json').exists():
        from dataset_readme import write_readme
        write_readme(root)
    marker.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--probe-type', required=True)
    args = parser.parse_args()
    update(args.root, args.probe_type)
