#!/usr/bin/env python3

import argparse
import csv
import shutil
import statistics
import subprocess
import sys
from pathlib import Path


def default_output_path(processed_dir):
    return processed_dir.parent / "probe_preview.mp4"


def read_pgm_payload(path):
    with path.open("rb") as f:
        magic = f.readline().strip()
        if magic != b"P5":
            raise RuntimeError(f"{path} is not a binary PGM/P5 file")

        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        width, height = [int(value) for value in line.split()]

        max_value = int(f.readline().strip())
        if max_value > 255:
            raise RuntimeError(f"{path} uses PGM max value {max_value}, expected <= 255")

        payload = f.read()
    return width, height, payload


def load_frames(processed_dir, metadata_path=None):
    metadata_path = metadata_path or (processed_dir / "frame_metadata.csv")
    if not metadata_path.exists():
        raise RuntimeError(f"Missing metadata CSV: {metadata_path}")

    frames = []
    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rel_path = row.get("path", "")
            if not rel_path:
                continue
            frame_path = processed_dir.parent.parent / rel_path
            if not frame_path.exists():
                frame_path = processed_dir / Path(rel_path).name
            if not frame_path.exists():
                continue

            width = int(row.get("width") or 0)
            height = int(row.get("height") or 0)
            encoding = row.get("encoding") or ("mono8" if frame_path.suffix == ".pgm" else "rgba8")
            fps = float(row.get("fps") or 0.0)
            timestamp_ns = int(row.get("clarius_timestamp_ns") or 0)
            frame_index = int(row.get("frame_index") or len(frames))
            frames.append(
                {
                    "index": frame_index,
                    "path": frame_path,
                    "width": width,
                    "height": height,
                    "encoding": encoding,
                    "fps": fps,
                    "timestamp_ns": timestamp_ns,
                }
            )

    frames.sort(key=lambda item: item["index"])
    if not frames:
        raise RuntimeError(f"No frames found in {processed_dir}")
    return frames


def choose_fps(frames, requested_fps):
    if requested_fps > 0:
        return requested_fps
    timestamps = [frame["timestamp_ns"] for frame in frames]
    # One video frame per acquired image. Estimate a constant playback rate
    # from active acquisition intervals; do not turn freezes or intervals
    # removed by quality filtering into long repeated-frame holds.
    active_deltas = [(timestamps[i + 1] - timestamps[i]) / 1e9
                     for i in range(len(timestamps) - 1)
                     if timestamps[i] > 0 and timestamps[i + 1] > timestamps[i]
                     and timestamps[i + 1] - timestamps[i] <= 250_000_000]
    if active_deltas:
        return 1.0 / statistics.mean(active_deltas)
    return 30.0


def frame_geometry(frames):
    first = frames[0]
    width = first["width"]
    height = first["height"]
    encoding = first["encoding"]

    if first["path"].suffix == ".pgm" and (width == 0 or height == 0):
        width, height, _ = read_pgm_payload(first["path"])
        encoding = "mono8"

    if width <= 0 or height <= 0:
        raise RuntimeError("Could not infer frame width/height from metadata")

    for frame in frames:
        if frame["width"] not in (0, width) or frame["height"] not in (0, height):
            raise RuntimeError("All frames must have the same width and height")
        if frame["encoding"] != encoding:
            raise RuntimeError("All frames must have the same encoding")

    return width, height, encoding


def run_ffmpeg(frames, output_path, fps, crf, preset, scale):
    width, height, encoding = frame_geometry(frames)
    if encoding == "mono8":
        input_pix_fmt = "gray"
        expected_bytes = width * height
    elif encoding == "rgba8":
        input_pix_fmt = "rgba"
        expected_bytes = width * height * 4
    else:
        raise RuntimeError(f"Unsupported encoding: {encoding}")

    filters = []
    if scale > 0:
        filters.append(f"scale={scale}:-2")
    vf_args = ["-vf", ",".join(filters)] if filters else []

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        input_pix_fmt,
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6g}",
        "-i",
        "-",
        *vf_args,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        assert proc.stdin is not None
        for frame in frames:
            if encoding == "mono8" and frame["path"].suffix == ".pgm":
                _, _, payload = read_pgm_payload(frame["path"])
            else:
                payload = frame["path"].read_bytes()

            if len(payload) < expected_bytes:
                raise RuntimeError(
                    f"{frame['path']} has {len(payload)} bytes, expected {expected_bytes}"
                )
            proc.stdin.write(payload[:expected_bytes])
    except BrokenPipeError as exc:
        raise RuntimeError("ffmpeg stopped while receiving frames") from exc
    finally:
        if proc.stdin:
            proc.stdin.close()

    return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}")


def run_opencv(frames, output_path, fps, scale):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OpenCV Python is not available") from exc

    width, height, encoding = frame_geometry(frames)
    output_width = scale if scale > 0 else width
    output_height = int(round(height * output_width / width))
    if output_height % 2:
        output_height += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (output_width, output_height),
        True,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {output_path}")

    try:
        for frame in frames:
            if encoding == "mono8":
                if frame["path"].suffix == ".pgm":
                    _, _, payload = read_pgm_payload(frame["path"])
                    img = np.frombuffer(payload, dtype=np.uint8).reshape((height, width))
                else:
                    img = np.frombuffer(frame["path"].read_bytes(), dtype=np.uint8)
                    img = img[: width * height].reshape((height, width))
                bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif encoding == "rgba8":
                expected_bytes = width * height * 4
                payload = frame["path"].read_bytes()[:expected_bytes]
                rgba = np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 4))
                bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            else:
                raise RuntimeError(f"Unsupported encoding: {encoding}")

            if (output_width, output_height) != (width, height):
                bgr = cv2.resize(
                    bgr, (output_width, output_height), interpolation=cv2.INTER_AREA
                )
            writer.write(bgr)
    finally:
        writer.release()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a compressed MP4 video from a clarius/processed folder."
    )
    parser.add_argument("processed_dir", type=Path, help="Path to clarius/processed")
    parser.add_argument(
        "--metadata-csv", type=Path,
        help="Alternative frame manifest, e.g. quality_control/frame_metadata_clean.csv",
    )
    parser.add_argument("-o", "--output", type=Path, help="Output .mp4 path")
    parser.add_argument("--fps", type=float, default=0.0, help="Override output FPS")
    parser.add_argument(
        "--crf",
        type=int,
        default=28,
        help="H.264 quality/size: lower is better quality, 23 default-ish, 28 smaller",
    )
    parser.add_argument(
        "--preset",
        default="medium",
        choices=["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"],
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=960,
        help="Output width in pixels. Use 0 to keep original size.",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "ffmpeg", "opencv"],
        help="Video backend. auto uses ffmpeg when available, then OpenCV.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    processed_dir = args.processed_dir.expanduser().resolve()
    if not processed_dir.is_dir():
        print(f"Not a directory: {processed_dir}", file=sys.stderr)
        return 2

    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else default_output_path(processed_dir).resolve()
    )

    try:
        metadata_path = args.metadata_csv.expanduser().resolve() if args.metadata_csv else None
        frames = load_frames(processed_dir, metadata_path)
        fps = choose_fps(frames, args.fps)
        if args.backend == "ffmpeg" or (
            args.backend == "auto" and shutil.which("ffmpeg")
        ):
            run_ffmpeg(frames, output_path, fps, args.crf, args.preset, args.scale)
        elif args.backend in {"auto", "opencv"}:
            print(
                "ffmpeg not found; using OpenCV fallback (mp4v, less compact than H.264)."
            )
            run_opencv(frames, output_path, fps, args.scale)
        else:
            raise RuntimeError("ffmpeg not found")
    except FileNotFoundError as exc:
        if exc.filename == "ffmpeg":
            print("ffmpeg not found. Install ffmpeg or load it in PATH.", file=sys.stderr)
        else:
            print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved video: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
