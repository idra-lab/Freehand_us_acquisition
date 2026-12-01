#!/usr/bin/env python3
"""Interpolate a session's IMU at arbitrary ROS/OptiTrack or Clarius timestamps.

ROS targets use the same association clock as mocap/US, including the session's
manual residual time offset. Never extrapolate or interpolate across >100 ms.
"""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path

VECTORS = 'gx gy gz ax ay az mx my mz'.split()
QUATERNION = 'qw qx qy qz'.split()


def unit(q):
    norm = math.sqrt(sum(x*x for x in q))
    if not math.isfinite(norm) or norm < 1e-10:
        raise ValueError('Invalid quaternion')
    return [x/norm for x in q]


def interpolate(samples, times, target, max_gap_ns=100_000_000):
    index = bisect.bisect_left(times, target)
    if index == len(times) or (index == 0 and times[index] != target):
        return None
    left = index if times[index] == target else index - 1
    t0, t1 = times[left], times[index]
    if t1 - t0 > max_gap_ns:
        return None
    f = 0.0 if t0 == t1 else (target-t0)/(t1-t0)
    a, b = samples[left], samples[index]
    try:
        qa = unit([float(a[k]) for k in QUATERNION])
        qb = unit([float(b[k]) for k in QUATERNION])
        dot = sum(x*y for x, y in zip(qa, qb))
        if dot < 0:
            dot, qb = -dot, [-x for x in qb]
        dot = min(1.0, max(0.0, dot))
        wa, wb = 1-f, f
        if dot < 0.9995:
            theta = math.acos(dot)
            wa, wb = (math.sin((1-f)*theta)/math.sin(theta),
                      math.sin(f*theta)/math.sin(theta))
        q = unit([wa*x+wb*y for x, y in zip(qa, qb)])
        values = {k: float(a[k])+f*(float(b[k])-float(a[k])) for k in VECTORS}
        if not all(math.isfinite(v) for v in values.values()):
            return None
        values.update(zip(QUATERNION, q))
        values.update(left_clarius_timestamp_ns=t0, right_clarius_timestamp_ns=t1)
        return values
    except (ValueError, OverflowError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--targets', type=Path, required=True, help='CSV of target times')
    parser.add_argument('--timestamp-column', default='timestamp_ns')
    parser.add_argument('--clock', choices=['ros', 'clarius'], default='ros')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-gap-ms', type=float, default=100.0)
    args = parser.parse_args()
    if not math.isfinite(args.max_gap_ms) or args.max_gap_ms <= 0:
        parser.error('--max-gap-ms must be positive and finite')
    with (args.session/'imu/imu.csv').open() as stream:
        raw = list(csv.DictReader(stream))
    samples, times = [], []
    for row in raw:
        t = int(row['timestamp_ns'])
        if times and t < times[-1]:
            raise SystemExit('IMU clock regressed; split clock epochs before resampling')
        if not times or t != times[-1]:
            samples.append(row)
            times.append(t)
    mapping = None
    if args.clock == 'ros':
        mapping = json.loads((args.session/'session.json').read_text())['temporal_synchronization']
        if not mapping['clock_mapping_valid']:
            raise SystemExit('No valid Clarius-to-ROS map; use native targets or more data')
    # Protect recorded inputs against accidental truncation.
    if args.output.resolve() in {
            args.targets.resolve(), (args.session/'imu/imu.csv').resolve(),
            (args.session/'session.json').resolve()}:
        parser.error('Output must not overwrite a recording input')
    with args.targets.open() as stream:
        targets = [int(row[args.timestamp_column]) for row in csv.DictReader(stream)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        columns = ['target_index', 'target_timestamp_ns', 'target_clock',
                   'clarius_timestamp_ns', 'imu_valid', 'left_clarius_timestamp_ns',
                   'right_clarius_timestamp_ns'] + VECTORS + QUATERNION
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index, timestamp in enumerate(targets):
            native = timestamp
            if mapping:
                # Subtract integer epoch origins before converting to float.
                intercept = round(mapping['ros_intercept_at_clarius_origin_ns'])
                offset = round(mapping['manual_us_mocap_time_offset_ms'] * 1e6)
                native = int(mapping['clarius_origin_timestamp_ns']) + round(
                    (timestamp-offset-intercept)/mapping['ros_ns_per_clarius_ns'])
            result = interpolate(samples, times, native, round(args.max_gap_ms*1e6))
            row = dict(target_index=index, target_timestamp_ns=timestamp,
                       target_clock=args.clock, clarius_timestamp_ns=native,
                       imu_valid=int(result is not None))
            row.update(result or {})
            writer.writerow(row)


if __name__ == '__main__':
    main()
