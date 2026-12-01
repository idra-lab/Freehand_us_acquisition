"""Create ultrasound MP4 viewing copies from embedded PNGs."""
import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from tqdm.auto import tqdm


VIDEO_COPY_DESCRIPTION = 'videos/observation.images.ultrasound (H.264 MP4 viewing copies; see meta/ultrasound_videos.json)'


def write_ultrasound_videos(root):
    root = Path(root)
    info = json.loads((root/'meta/info.json').read_text())
    destination = root/'videos/observation.images.ultrasound'
    destination.parent.mkdir(exist_ok=True)
    if destination.is_symlink() or destination.exists() and any(
        path.is_symlink() or not path.is_file() or not re.fullmatch(r'episode_\d+\.(mkv|mp4)', path.name)
        for path in destination.iterdir()
    ):
        raise ValueError(f'Unexpected contents in {destination}')
    with TemporaryDirectory(prefix='.ultrasound-', dir=destination.parent) as staging:
        staging = Path(staging)
        encoded = staging/'encoded'
        encoded.mkdir()
        manifest = encode_episodes(root, info, encoded, destination.relative_to(root))
        manifest_path = staging/'manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2))
        backup = staging/'previous'
        if destination.exists():
            destination.rename(backup)
        try:
            encoded.rename(destination)
            manifest_path.replace(root/'meta/ultrasound_videos.json')
        except OSError:
            if destination.exists():
                destination.rename(encoded)
            if backup.exists():
                backup.rename(destination)
            raise
    return manifest


def encode_episodes(root, info, destination, relative_destination):
    entries = []
    container = None
    current = None
    try:
        files = sorted((root/'data').rglob('*.parquet'))
        with tqdm(total=info['total_frames'], desc='Ultrasound MP4 copies', unit='frame') as progress:
            for file in files:
                for batch in pq.ParquetFile(file).iter_batches(batch_size=32, columns=[
                        'observation.images.ultrasound', 'episode_index', 'frame_index', 'index']):
                    for row in batch.to_pylist():
                        episode = row['episode_index']
                        if episode != current:
                            if container is not None:
                                for packet in stream.encode(): container.mux(packet)
                                container.close()
                                container = None
                            if any(e['episode_index'] == episode for e in entries):
                                raise ValueError('Non-contiguous episode in ultrasound video export')
                            path = destination/f'episode_{episode:06d}.mp4'
                            if path.exists(): raise ValueError(f'Video copy already exists: {path}')
                            container = av.open(str(path), 'w', options={'movflags': '+faststart'})
                            stream = container.add_stream('libx264', rate=info['fps'],
                                                          options={'preset': 'veryfast', 'crf': '18', 'threads': '2'})
                            stream.pix_fmt = 'yuv420p'
                            current = episode
                            entries.append(dict(episode_index=episode, path=str(relative_destination/path.name),
                                                first_index=row['index'], frames=0))
                        with Image.open(io.BytesIO(row['observation.images.ultrasound']['bytes'])) as im:
                            pixels = np.asarray(im.convert('RGB'))
                        height, width = pixels.shape[:2]
                        if height % 2 or width % 2:
                            pixels = np.pad(pixels, ((0, height % 2), (0, width % 2), (0, 0)), mode='edge')
                        if entries[-1]['frames'] == 0:
                            stream.height, stream.width = pixels.shape[:2]
                        frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
                        frame.pts = row['frame_index']
                        for packet in stream.encode(frame): container.mux(packet)
                        entries[-1]['frames'] += 1
                        progress.update(1)
        if container is not None:
            for packet in stream.encode(): container.mux(packet)
    finally:
        if container is not None: container.close()
    if sum(entry['frames'] for entry in entries) != info['total_frames']:
        raise ValueError('Ultrasound video frame count differs from LeRobot metadata')
    return dict(codec='h264', container='mp4', lossless=False, fps=info['fps'],
                role='Auxiliary viewing copy; the LeRobot feature remains embedded lossless PNGs',
                episodes=entries)
