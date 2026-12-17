#!/usr/bin/env python3
"""Create an immutable, self-contained calibration snapshot for a session."""

import argparse
import json
import shutil
from pathlib import Path

import yaml


def resolve(source_config, value):
    path = Path(value)
    return path if path.is_absolute() else (source_config.parent / path).resolve()


def copy_reference(document, section, key, target_name, source_config,
                   calibration_dir, copied, replacements):
    value = document.get(section, {}).get(key)
    if not value:
        return
    source = resolve(source_config, value)
    if not source.exists():
        raise RuntimeError(f"missing calibration dependency: {source}")
    target = calibration_dir / target_name
    shutil.copy2(source, target)
    replacements.append((str(value), target_name))
    copied[target_name] = {"source": str(source)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--alignment", required=True, type=Path)
    parser.add_argument("--transforms", type=Path)
    args = parser.parse_args()
    session = args.session.resolve()
    source = args.alignment.resolve()
    if not source.exists():
        raise SystemExit(f"missing active alignment calibration: {source}")
    calibration = session / "calibration"
    if (calibration / "phantom_alignment.yaml").exists():
        raise SystemExit(f"refusing to overwrite existing session calibration: {calibration}")
    calibration.mkdir(parents=True, exist_ok=True)
    document = yaml.safe_load(source.read_text())
    assembly = Path(document.get("probe_stl_reference", {}).get("stl_path", ""))
    model = "l7hd3" if assembly.name == "l7hd3_assembly.stl" else "palhd3"
    copied = {}
    replacements = []
    copy_reference(document, "phantom_stl_alignment", "markers_csv",
                   "phantom_markers_corrected.csv", source, calibration, copied,
                   replacements)
    copy_reference(document, "phantom_stl_alignment", "uncorrected_markers_csv",
                   "phantom_markers_original.csv", source, calibration, copied,
                   replacements)
    copy_reference(document, "probe_stl_reference", "marker_frames_csv",
                   "probe_marker_frames.csv", source, calibration, copied,
                   replacements)
    copy_reference(document, "probe_image_plane", "calibration_file",
                   "probe_image_plane_calibration.json", source, calibration, copied,
                   replacements)
    copy_reference(document, "probe_image_plane", "original_calibration_file",
                   "probe_image_plane_original.json", source, calibration, copied,
                   replacements)
    output = calibration / "phantom_alignment.yaml"
    # Preserve the exact formatting expected by offline_viewer's lightweight
    # parser; only make dependency paths session-local.
    snapshot_text = source.read_text()
    for old, new in replacements:
        snapshot_text = snapshot_text.replace(old, new)
    # Meshes stay in the project instead of being duplicated for every sweep.
    # Resolve them before moving the YAML into the session directory.
    for section in ("phantom_stl_alignment", "probe_stl_reference"):
        value = document.get(section, {}).get("stl_path")
        if value:
            snapshot_text = snapshot_text.replace(str(value), str(resolve(source, value)))
    copied[output.name] = {"source": str(source)}
    if args.transforms:
        transforms = args.transforms.resolve()
        if not transforms.exists():
            raise SystemExit(f"missing transforms calibration: {transforms}")
        target = calibration / "transforms.yaml"
        # Keep static sensor geometry, but derive all RB-local probe fit values
        # from the same alignment used by acquisition and session playback.
        transform_data = yaml.safe_load(transforms.read_text())
        tip = document["probe_tracking_point"]["point_in_probe_rigid_body_m"]
        rpy = document["probe_stl_reference"]["rpy_rad"]
        transform_data.setdefault("probe_tip_calibration", {})["tip_point_in_probe_rigid_body_m"] = tip
        transform_data.setdefault("bota_mocap_orientation", {})["probe_cad_to_rigid_body_rpy_rad"] = rpy
        target.write_text(yaml.safe_dump(transform_data, sort_keys=False))
        copied[target.name] = {
            "source": str(transforms), "alignment_source": str(source),
            "derived_probe_fit": True}
        for name in ("bota_active_payload.yaml", "bota_final_payload_calibration.yaml"):
            payload = transforms.parent / name
            if payload.exists():
                target = calibration / name
                shutil.copy2(payload, target)
                copied[target.name] = {"source": str(payload)}
        imu_geometry = transforms.parent / ("clarius_imu_geometry_l7.yaml" if model == "l7hd3"
                                            else "clarius_imu_geometry.yaml")
        if model == "l7hd3" and not imu_geometry.is_file():
            raise RuntimeError(f"missing L7 IMU geometry: {imu_geometry}")
        if imu_geometry.exists():
            target = calibration / "clarius_imu_geometry.yaml"
            geometry_text = imu_geometry.read_text()
            geometry_config = yaml.safe_load(geometry_text)
            for key in ("reference_mesh", "cage_mesh", "imu_frames_json"):
                value = geometry_config.get(key)
                if value:
                    if model == "l7hd3":
                        resolved = str(resolve(source, assembly).parent / Path(value).name)
                    else:
                        resolved = str(resolve(imu_geometry.resolve(), value))
                    geometry_text = geometry_text.replace(str(value), resolved)
                    geometry_config[key] = resolved
            target.write_text(geometry_text)
            copied[target.name] = {
                "source": str(imu_geometry)}
            cage_path = geometry_config.get("cage_mesh")
            if cage_path:
                report = Path(cage_path).parent / "clarius_imu_geometry.json"
                if report.exists():
                    target = calibration / report.name
                    shutil.copy2(report, target)
                    copied[target.name] = {
                        "source": str(report)}
                imu_frames = Path(geometry_config.get("imu_frames_json", Path(cage_path).parent / "imu_frames.json"))
                if model == "l7hd3" and not imu_frames.is_file():
                    raise RuntimeError(f"missing L7 frame definitions: {imu_frames}")
                if imu_frames.exists():
                    target = calibration / "imu_frames.json"
                    shutil.copy2(imu_frames, target)
                    copied[target.name] = {
                        "source": str(imu_frames)}
    manifest = {
        "schema_version": 1,
        "probe_asset_model": model,
        "type": "immutable_acquisition_time_calibration_snapshot",
        "files": copied,
    }
    (calibration / "calibration_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    output.write_text(snapshot_text)
    print(f"Calibration snapshot saved: {output}")


if __name__ == "__main__":
    main()
