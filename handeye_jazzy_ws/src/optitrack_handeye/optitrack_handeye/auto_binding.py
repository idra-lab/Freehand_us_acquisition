"""Bind a newly saved hand-eye result to the camera observed by this launch."""
import hashlib
import json
import time
from pathlib import Path
import fcntl
import numpy as np
import yaml
from transforms3d.quaternions import quat2mat, mat2quat
from .calibration_sync import atomic_write, converted_entry, workspace_root, CONVENTION


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def matrix(value):
    m = np.eye(4)
    q = value['quaternion_xyzw']
    m[:3, :3] = quat2mat([q[3], *q[:3]])
    m[:3, 3] = value['translation_m']
    return m


def packed(m):
    q = mat2quat(m[:3, :3])
    return dict(translation_m=m[:3, 3].tolist(), quaternion_xyzw=q[[1, 2, 3, 0]].tolist(),
                matrix_4x4=m.tolist())


class CameraBinding:
    def __init__(self, model, serial, target_body, marker_frame, root=None, source_dir=None, sensor="rgb"):
        self.root = Path(root) if root else workspace_root()
        if sensor not in ("rgb", "ir"):
            raise ValueError("Unsupported calibration sensor")
        self.sensor = sensor
        self.model, self.serial = model, serial.lstrip('_')
        self.target_body, self.marker_frame = str(target_body), marker_frame
        mapping = json.loads((self.root/'calibration/cameras/optitrack_camera_mapping.json').read_text())
        self.body = str(mapping['d415' if model == 'd405' else model])
        self.source = (Path(source_dir) if source_dir else Path.home()/'.ros2/easy_handeye2/calibrations')/(model+'_optitrack_probe2'+('_ir' if sensor == 'ir' else '')+'.calib')
        # Never attribute a pre-existing saved calibration to a newly connected unit.
        self.baseline = digest(self.source.read_bytes()) if self.source.exists() else None
        self.save_signature = self.source_signature()
        self.pending_signature = None
        self.samples = []
        self.last_seen = 0.
        self.started = False
        self.invalid = None

    def source_signature(self):
        if not self.source.exists():
            return None
        stat = self.source.stat()
        return (stat.st_ino, stat.st_mtime_ns, stat.st_size)

    def begin(self):
        self.started = True
        self.samples.clear()
        self.last_seen = 0.
        self.invalid = None
        self.baseline = digest(self.source.read_bytes()) if self.source.exists() else None
        self.save_signature = self.source_signature()
        self.pending_signature = None

    def observe(self, frame, translation, quaternion):
        if not self.started or self.pending_signature is None or len(self.samples) >= 200:
            return
        t, q = np.asarray(translation, dtype=float), np.asarray(quaternion, dtype=float)
        if frame != 'map' or not np.isfinite(np.r_[t, q]).all() or abs(np.linalg.norm(q)-1) > .01:
            self.invalid = 'Invalid camera marker pose or OptiTrack world frame; restart calibration.'
            return
        q /= np.linalg.norm(q)
        # Use a bounded, fresh window. A transient tracking spike must not
        # permanently poison an otherwise valid calibration session.
        if self.samples and time.monotonic()-self.last_seen > 1:
            self.samples.clear()
        self.invalid = None
        self.samples.append((t, q))
        self.samples = self.samples[-200:]
        self.last_seen = time.monotonic()

    def reference_pose(self):
        translations = np.array([s[0] for s in self.samples])
        quaternions = np.array([s[1] for s in self.samples])
        center = np.median(translations, axis=0)
        # Quaternion medoid is sign invariant and resists isolated pose flips.
        similarities = np.abs(quaternions @ quaternions.T)
        q = quaternions[np.argmax(np.median(similarities, axis=1))]
        distances = np.linalg.norm(translations-center, axis=1)
        angles = 2*np.arccos(np.clip(np.abs(quaternions @ q), 0, 1))
        keep = (distances <= .002) & (angles <= np.deg2rad(2))
        if keep.sum() < 100 or keep.mean() < .9:
            raise ValueError(f'Waiting for stable current camera body {self.body}: '
                             f'{int(keep.sum())}/{len(keep)} poses agree within 2 mm / 2 degrees.')
        _, vectors = np.linalg.eigh(quaternions[keep].T @ quaternions[keep])
        return matrix(dict(translation_m=translations[keep].mean(0),
                           quaternion_xyzw=vectors[:, -1])), int(keep.sum())

    def apply_saved(self):
        if not self.started or not self.source.exists():
            return False
        raw = self.source.read_bytes()
        checksum = digest(raw)
        signature = self.source_signature()
        if signature == self.save_signature and checksum == self.baseline:
            return False
        if signature != self.pending_signature:
            self.pending_signature = signature
            self.samples.clear()
            self.last_seen = 0.
            self.invalid = None
            return False
        if len(self.samples) < 200:
            return False
        if not self.serial or not self.serial.isalnum():
            raise ValueError('Automatic camera binding requires the camera started and verified by this launch (start_camera:=true).')
        if self.invalid:
            raise ValueError(self.invalid)
        if time.monotonic()-self.last_seen > 2:
            self.samples.clear()
            raise ValueError(f'Camera body {self.body} samples became stale; collecting 200 fresh post-save poses.')
        params = yaml.safe_load(raw)['parameters']
        if params.get('tracking_marker_frame') != self.marker_frame:
            raise ValueError('Saved ArUco frame differs from this calibration launch.')
        if self.sensor == 'ir':
            from .ir_binding import verify_depth_ir_geometry, make_ir_mount, save_ir_mount
            geometry = verify_depth_ir_geometry(self.serial)
            try:
                reference, inliers = self.reference_pose()
            except ValueError:
                self.samples.clear()
                raise
            evidence = dict(method='robust mean of 200 OptiTrack poses collected after IR hand-eye Save',
                samples=len(self.samples), inlier_samples=inliers,
                rejected_samples=len(self.samples)-inliers, calibration_target_body=self.target_body,
                tracking_marker_frame=self.marker_frame, factory_depth_to_infra1=geometry,
                factory_depth_to_infra1_identity_verified=True)
            mount = make_ir_mount(self.model, self.serial, self.body, raw, reference, evidence)
            if self.source.read_bytes() != raw or self.source_signature() != signature:
                raise ValueError('IR calibration changed during binding; collecting a new reference')
            samples = [dict(translation_m=t.tolist(), quaternion_xyzw=q.tolist()) for t,q in self.samples]
            save_ir_mount(self.root, mount, raw, samples)
            self.baseline, self.save_signature, self.pending_signature = checksum, signature, None
            return True
        geometry_path = self.root/'calibration/cameras'/f'camera_geometry_{self.serial}.json'
        geometry_raw = geometry_path.read_bytes()
        geometry = json.loads(geometry_raw)
        if str(geometry['camera_serial']) != self.serial:
            raise ValueError('Factory geometry serial differs from the selected camera.')
        fixed = converted_entry(self.model, raw, geometry, self.body)
        try:
            reference, inlier_count = self.reference_pose()
        except ValueError:
            self.samples.clear()
            raise
        # Hand-eye estimates map_T_color from RGB ArUco and live CameraInfo.
        # The permanent mount is body_T_color, independent of camera placement.
        transform = yaml.safe_load(raw)['transform']
        world_color = matrix(dict(
            translation_m=[transform['translation'][a] for a in 'xyz'],
            quaternion_xyzw=[transform['rotation'][a] for a in 'xyzw']))
        body_color = np.linalg.inv(reference) @ world_color
        factory = geometry['depth_to_color']
        color_depth = np.eye(4)
        color_depth[:3,:3] = quat2mat(mat2quat(np.array(factory['rotation_column_major']).reshape(3,3,order='F')))
        color_depth[:3,3] = factory['translation_m']
        # Depth/cloud compatibility uses only factory geometry, never an IR fit.
        body_depth = body_color @ color_depth
        binding = dict(method='robust mean of 200 OptiTrack poses collected after hand-eye Save',
            handeye_sha256=checksum, factory_calibration_sha256=digest(geometry_raw),
            reference_world_T_body=packed(reference), samples=len(self.samples),
            inlier_samples=inlier_count, rejected_samples=len(self.samples)-inlier_count,
            calibration_target_body=self.target_body, tracking_marker_frame=self.marker_frame,
            matrix_convention='parent_T_child; row-major 4x4; column vectors; metres',
            composition='body_T_color = inverse(reference_world_T_body) @ reference_world_T_color',
            optical_source='RGB ArUco hand-eye with live color CameraInfo',
            color_reference_frame=self.model+'_color_optical_frame',
            reference_world_T_color=packed(world_color))
        mount = dict(schema_version=1, camera_serial=self.serial,
            convention='camera_optical_T_camera_body', camera_body_at_calibration=self.body,
            reference_frame=fixed['reference_frame'], **packed(np.linalg.inv(body_depth)),
            rigid_body_T_reference_frame=packed(body_depth),
            marker_binding=binding, rigid_body_T_color_optical_frame=packed(body_color),
            depth_T_color_optical_frame=packed(np.linalg.inv(color_depth)))
        mount_raw = (json.dumps(mount, indent=2)+'\n').encode()
        mount_path = geometry_path.with_name(f'camera_mount_{self.serial}.json')
        entry = dict(rigid_body_name=self.body, camera_serial=self.serial,
            reference_frame=fixed['reference_frame'], calibration_mode='tracked_camera',
            rigid_body_T_reference_frame=packed(body_depth),
            rigid_body_T_color_optical_frame=mount['rigid_body_T_color_optical_frame'],
            depth_T_color_optical_frame=mount['depth_T_color_optical_frame'],
            source_mount_file=mount_path.name, source_sha256=digest(mount_raw),
            source_handeye_file=fixed['source_handeye_file'], source_handeye_sha256=checksum,
            calibration_method='handeye_bound_to_camera_markers', marker_binding=binding)
        archive = self.root/'calibration/handeye'
        archive.mkdir(parents=True, exist_ok=True)
        with (archive/'sync.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active = self.root/'calibration/realsense_optitrack_extrinsics.yaml'
            old = active.read_bytes(); document = yaml.safe_load(old)
            if document.get('convention') != CONVENTION:
                raise ValueError('Unsupported active calibration convention')
            atomic_write(archive/f'active_before_{digest(old)}.yaml', old)
            for path in (mount_path, archive/entry['source_handeye_file']):
                if path.exists():
                    previous = path.read_bytes()
                    atomic_write(archive/f'{path.stem}_before_{digest(previous)}{path.suffix}', previous)
            atomic_write(archive/f'{self.model}_{checksum}.calib', raw)
            atomic_write(archive/f'{self.model}_{checksum}_binding.json', (json.dumps(binding, indent=2)+'\n').encode())
            atomic_write(mount_path, mount_raw)
            atomic_write(archive/entry['source_handeye_file'], raw)
            document['cameras'][self.model] = entry
            atomic_write(active, yaml.safe_dump(document, sort_keys=False).encode())
        self.baseline = checksum
        self.save_signature = signature
        self.pending_signature = None
        return True
