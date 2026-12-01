"""Register existing ultrasound MP4 copies as a LeRobot v3 video feature.

Default is a read-only preflight. --apply registers the
video without encoding or changing data Parquets, PNGs, or annotations.
"""
import argparse
import copy
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

KEY = 'observation.images.ultrasound_video'
SOURCE = 'observation.images.ultrasound'


def prepare(root):
    root = Path(root).resolve()
    for marker in ('CONVERSION_INCOMPLETE', 'METADATA_UPDATE_INCOMPLETE'):
        if (root / marker).exists():
            raise ValueError(f'{root}: incomplete update/conversion')
    info = json.loads((root / 'meta/info.json').read_text())
    if KEY in info['features']:
        raise ValueError(f'{root}: feature already registered')
    manifest = json.loads((root / 'meta/ultrasound_videos.json').read_text())
    entries = {e['episode_index']: e for e in manifest['episodes']}
    episode_files = sorted((root / 'meta/episodes').rglob('*.parquet'))
    updates, links, seen = {}, [], set()
    video_info = None
    for path in episode_files:
        table = pq.read_table(path)
        rows = table.to_pylist()
        columns = {suffix: [] for suffix in ('chunk_index', 'file_index', 'from_timestamp', 'to_timestamp')}
        for row in rows:
            index = row['episode_index']
            if index in seen:
                raise ValueError('Duplicate episode')
            seen.add(index)
            entry = entries[index]
            source = (root / entry['path']).resolve(strict=True)
            probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_streams', '-of', 'json', str(source)]))['streams'][0]
            frames = int(probe['nb_frames'])
            if frames != row['length'] or frames != entry['frames']:
                raise ValueError(f'{source}: frame count mismatch')
            if Fraction(probe['avg_frame_rate']) != Fraction(info['fps']):
                raise ValueError(f'{source}: FPS mismatch')
            if entry['first_index'] != row['dataset_from_index']:
                raise ValueError('Episode start mismatch')
            if abs(float(probe.get('start_time', 0))) > 1e-6:
                raise ValueError('Video must start at zero')
            if abs(float(probe['duration']) - frames / info['fps']) > 1 / info['fps']:
                raise ValueError('Video duration mismatch')
            shape = [probe['height'], probe['width'], 3]
            expected = info['features'][SOURCE]['shape']
            if shape != [expected[0] + expected[0] % 2, expected[1] + expected[1] % 2, 3]:
                raise ValueError('Unexpected video dimensions')
            feature = dict(dtype='video', shape=shape, names=['height', 'width', 'channel'],
                info={'video.height': shape[0], 'video.width': shape[1], 'video.codec': probe['codec_name'],
                      'video.pix_fmt': probe['pix_fmt'], 'video.fps': info['fps'],
                      'video.channels': 3, 'is_depth_map': False, 'has_audio': False})
            if video_info is not None and feature != video_info:
                raise ValueError('Inconsistent episode video formats')
            video_info = feature
            chunk, file_index = divmod(index, info.get('chunks_size', 1000))
            destination = root / info['video_path'].format(video_key=KEY, chunk_index=chunk, file_index=file_index)
            if destination.exists() and not destination.samefile(source):
                raise ValueError(f'Refusing to overwrite {destination}')
            links.append((source, destination))
            for suffix, value in [('chunk_index', chunk), ('file_index', file_index),
                                  ('from_timestamp', 0.0), ('to_timestamp', frames / info['fps'])]:
                columns[suffix].append(value)
        for suffix, values in columns.items():
            table = table.append_column(f'videos/{KEY}/{suffix}', pa.array(values,
                type=pa.float64() if suffix.endswith('timestamp') else pa.int64()))
        # LeRobot statistics describe the source images before video compression.
        for name in list(table.column_names):
            if name.startswith(f'stats/{SOURCE}/'):
                table = table.append_column(name.replace(SOURCE, KEY), table[name])
        updates[path.relative_to(root)] = table
    if not seen or seen != set(entries) or len(seen) != info['total_episodes']:
        raise ValueError('Episode metadata mismatch')
    info['features'][KEY] = video_info
    if 'total_videos' in info:
        info['total_videos'] += len(seen)
    stats = json.loads((root / 'meta/stats.json').read_text())
    stats[KEY] = copy.deepcopy(stats[SOURCE])
    updates[Path('meta/info.json')] = info
    updates[Path('meta/stats.json')] = stats
    return root, updates, links


def apply(plan):
    root, updates, links = plan
    # Retain only metadata in memory for rollback; no permanent backup folders.
    originals = {relative: (root / relative).read_bytes() for relative in updates}
    marker = root / 'METADATA_UPDATE_INCOMPLETE'
    marker.write_text('Registering existing ultrasound video; do not use until complete.\n')
    created = []
    try:
        for source, destination in links:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                os.link(source, destination)
                created.append(destination)
        for relative, value in updates.items():
            destination = root / relative
            temporary = destination.with_suffix(destination.suffix + '.us-video.tmp')
            if isinstance(value, pa.Table):
                pq.write_table(value, temporary, compression='snappy')
            else:
                temporary.write_text(json.dumps(value, indent=2) + '\n')
            temporary.replace(destination)
    except Exception:
        for relative in updates:
            (root / relative).write_bytes(originals[relative])
        for path in created:
            path.unlink()
        marker.unlink()
        raise
    marker.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    plans = [prepare(root) for root in args.roots]
    for plan in plans:
        if args.apply:
            apply(plan)
        print(('Updated' if args.apply else 'Preflight OK'), plan[0], flush=True)
