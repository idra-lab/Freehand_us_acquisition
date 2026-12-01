#!/usr/bin/env python3
"""Mask processed RGBA ultrasound pixels below a physical image depth."""

import argparse
import csv
import json
import math
from pathlib import Path


def mask_session(session: Path, depth_mm: float) -> tuple[int, set[int]]:
    metadata = session / "clarius/processed/frame_metadata.csv"
    if not metadata.is_file():
        raise RuntimeError(f"missing frame metadata: {metadata}")

    processed = 0
    geometries: set[tuple[float, float, float]] = set()
    black_rows: dict[tuple[int, int, float, float, float], list[tuple[int, int]]] = {}
    with metadata.open(newline="") as stream:
        for row in csv.DictReader(stream):
            width = int(row["width"])
            height = int(row["height"])
            spacing_mm = float(row["pixel_spacing_mm"])
            origin_x_mm = float(row["origin_x_microns"]) * 1e-3
            origin_y_mm = float(row["origin_y_microns"]) * 1e-3
            geometries.add((spacing_mm, origin_x_mm, origin_y_mm))

            geometry = (width, height, spacing_mm, origin_x_mm, origin_y_mm)
            spans = black_rows.get(geometry)
            if spans is None:
                spans = []
                for y in range(height):
                    physical_y = origin_y_mm + y * spacing_mm
                    remaining = depth_mm * depth_mm - physical_y * physical_y
                    if remaining <= 0:
                        spans.append((0, 0))
                        continue
                    half_width = math.sqrt(remaining)
                    first = max(0, math.ceil((-half_width - origin_x_mm) / spacing_mm))
                    last = min(width, math.floor((half_width - origin_x_mm) / spacing_mm) + 1)
                    spans.append((first, max(first, last)))
                black_rows[geometry] = spans

            image = session / row["path"]
            expected = width * height * 4
            if image.stat().st_size != expected:
                raise RuntimeError(
                    f"unexpected RGBA size for {image}: "
                    f"{image.stat().st_size}, expected {expected}"
                )

            # Preserve dimensions and alpha; black out pixels whose radial
            # distance from the fan origin exceeds the requested depth.
            payload = bytearray(image.read_bytes())
            for y, (first, last) in enumerate(spans):
                row_start = y * width * 4
                for begin, end in ((0, first), (last, width)):
                    if begin >= end:
                        continue
                    start = row_start + begin * 4
                    stop = row_start + end * 4
                    payload[start:stop] = b"\x00\x00\x00\xff" * (end - begin)
            image.write_bytes(payload)
            processed += 1

    manifest = {
        "operation": "mask_below_image_depth",
        "depth_mm": depth_mm,
        "coordinate_convention": (
            "radial distance from (origin_x_microns, origin_y_microns), "
            "using pixel_spacing_mm"
        ),
        "image_geometries": [
            {"pixel_spacing_mm": spacing, "origin_x_mm": ox, "origin_y_mm": oy}
            for spacing, ox, oy in sorted(geometries)
        ],
        "frames_modified": processed,
        "source_images_preserved": False,
        "note": "Only this copied session was modified; dimensions and metadata are unchanged.",
    }
    (session / "depth_mask.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return processed, {round(depth_mm / spacing) for spacing, _, _ in geometries}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Folder containing session directories")
    parser.add_argument("--depth-mm", type=float, default=70.0)
    args = parser.parse_args()

    if args.depth_mm <= 0:
        raise SystemExit("--depth-mm must be positive")
    sessions = sorted(p.parent.parent.parent for p in args.root.glob("*/clarius/processed/frame_metadata.csv"))
    if not sessions:
        raise SystemExit(f"no sessions found below {args.root}")

    total = 0
    for session in sessions:
        count, cutoffs = mask_session(session, args.depth_mm)
        total += count
        print(f"{session.name}: masked {count} frames, axial cutoff rows≈{sorted(cutoffs)}")
    print(f"Done: masked {total} frames in {len(sessions)} sessions")


if __name__ == "__main__":
    main()
