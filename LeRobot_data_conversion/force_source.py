"""Resolve the same provenance-checked force correction as Digital Traj."""
from pathlib import Path
import hashlib
import json
import yaml

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT/'offline_viewer/config/force_playback_overrides.yaml'


def resolve_force_source(session, config=None):
    session = Path(session).resolve()
    config = Path(config) if config is not None else CONFIG
    if config.exists():
        for entry in (yaml.safe_load(config.read_text()) or {}).get('sessions', []):
            if Path(entry['source_session']).resolve() != session:
                continue
            directory = Path(entry['force_directory'])
            if not directory.is_absolute(): directory = config.parent/directory
            directory = directory.resolve()
            metadata = directory/'force_reprocessing.json'
            if not metadata.exists(): metadata = directory/'minus_z_reprocessing.json'
            data = json.loads(metadata.read_text())
            if Path(data['source_session']).resolve() != session:
                raise ValueError('Force correction belongs to another session')
            for name in ('force_by_frame.csv','wrench.csv'):
                if not (directory/name).is_file():
                    raise ValueError(f'Missing corrected force data: {directory/name}')
            # The correction must have been computed from this exact recording.
            hashes = data.get('source_sha256', {})
            if not hashes:
                raise ValueError('Force correction has no source checksums')
            for relative, expected in hashes.items():
                source = session/relative if '/' in relative else session/'force_sensor'/relative
                if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Force correction source checksum mismatch: {relative}')
            return dict(directory=directory, override=True, label=entry['label'],
                        archive_directory='meta/calibration/force_compensation_override', metadata=data)
    return dict(directory=session/'force_sensor', override=False,
                label='Compensation saved at acquisition',
                archive_directory='meta/calibration/force_sensor', metadata=None)


def force_provenance(session):
    resolved = resolve_force_source(session)
    snapshot = None
    snapshot_path = None
    for name in ('bota_active_payload.yaml', 'bota_supplied_payload.yaml'):
        candidate = Path(session)/'calibration'/name
        if candidate.is_file():
            snapshot = yaml.safe_load(candidate.read_text())
            snapshot_path = 'meta/calibration/acquisition/'+name
            break
    tare = Path(session)/'force_sensor/recording_tare.yaml'
    return dict(override=resolved['override'], label=resolved['label'],
                source=resolved['archive_directory'] if resolved['override'] else 'data/ (observation.meta.contact_force_torque)',
                reprocessing=resolved['metadata'],
                acquisition_payload_snapshot=snapshot,
                acquisition_payload_source=snapshot_path,
                acquisition_tare=yaml.safe_load(tare.read_text()) if tare.exists() else None)
