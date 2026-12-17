#!/usr/bin/env python3
"""Render the two RGB cameras and ultrasound with the saved LeRobot contact labels."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq

CAMERAS = ('observation.images.d415', 'observation.images.d435', 'observation.images.ultrasound_video')
KEY = 'observation.meta.contact'


def render_episode(root, info, episode, labels, output):
    fps = info['fps']
    command = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-filter_complex_threads', '2']
    for camera in CAMERAS:
        prefix = f'videos/{camera}/'
        path = info['video_path'].format(video_key=camera, chunk_index=episode[prefix+'chunk_index'],
                                         file_index=episode[prefix+'file_index'])
        start = episode[prefix+'from_timestamp']
        command.extend(['-ss', f'{start:.9f}', '-threads', '2', '-i', str(root/path)])
    command.extend(['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-video_size', '2x2',
                    '-framerate', str(fps), '-i', 'pipe:0'])
    colors = np.zeros((len(labels), 3), dtype=np.uint8)
    colors[labels == 0] = (255, 0, 255)
    colors[labels == -1] = (128, 128, 128)
    filters = [f'[{i}:v]scale=640:360,setsar=1,setpts=PTS-STARTPTS[v{i}]' for i in range(3)]
    filters.extend(['[3:v]scale=16:360,setsar=1,format=yuv420p,split[left][right]',
                    '[left][v0][v1][v2][right]hstack=inputs=5:shortest=1[out]'])
    command.extend(['-filter_complex', ';'.join(filters), '-map', '[out]', '-frames:v', str(len(labels)),
                    '-c:v', 'libx264', '-threads', '6', '-preset', 'veryfast', '-crf', '19',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)])
    subprocess.run(command, input=np.repeat(colors, 4, axis=0).tobytes(), check=True)
    count = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                     '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0', str(output)])
    if int(count) != len(labels):
        raise ValueError(f'Video frame count differs from the {len(labels)} contact labels')


def render(root, output):
    root, output = Path(root), Path(output)
    info = json.loads((root/'meta/info.json').read_text())
    episodes = pq.read_table(root/'meta/episodes').sort_by('episode_index').to_pylist()
    rows = pq.read_table(root/'data', columns=['episode_index', 'frame_index', KEY])
    rows = rows.sort_by([('episode_index', 'ascending'), ('frame_index', 'ascending')])
    indexes = np.asarray(rows['frame_index'])
    labels = np.asarray(rows[KEY].to_pylist()).reshape(-1)
    if not np.isin(labels, [-1, 0, 1]).all() or sum(e['length'] for e in episodes) != len(labels):
        raise ValueError('Invalid contact labels or episode lengths')
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        segments = []
        cursor = 0
        episode_ids = np.asarray(rows['episode_index'])
        for ep in episodes:
            segment = tmp/f'episode-{ep["episode_index"]}.mp4'
            span = slice(cursor, cursor+ep['length'])
            if (not np.all(episode_ids[span] == ep['episode_index']) or
                    not np.array_equal(indexes[span], np.arange(ep['length']))):
                raise ValueError('Unexpected episode or frame order')
            render_episode(root, info, ep, labels[span], segment)
            segments.append(segment)
            cursor += ep['length']
        result = segments[0]
        if len(segments) > 1:
            manifest = tmp/'segments.txt'
            manifest.write_text(''.join(f"file '{p.name}'\n" for p in segments))
            result = tmp/'result.mp4'
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'concat', '-i', str(manifest),
                            '-c', 'copy', '-movflags', '+faststart', str(result)], check=True)
        result.replace(output)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path, help='One exported LeRobot session')
    parser.add_argument('output', type=Path, help='Destination MP4')
    args = parser.parse_args()
    render(args.export, args.output)
