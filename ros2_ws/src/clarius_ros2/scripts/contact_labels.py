#!/usr/bin/env python3
"""Offline contact heuristic shared by acquisition postprocessing and export."""
import csv
import json
import math
from pathlib import Path

POLICY = {
    'version': 1, 'force_threshold_n': 1.5,
    'force_field': 'contact_force_norm_mean_n',
    'rule': 'Within each consecutive non-informative image run, contact=0 from the first to the last valid force <=1.5 N, including interior force spikes; otherwise contact=1.',
    'values': {'0': 'inferred non-contact', '1': 'contact by conservative default', '-1': 'unknown: missing/invalid force, image error or unavailable quality assessment'},
    'verification': 'Automatic heuristic, not manually verified physical contact. Original force values are unchanged.',
}

def rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))

def infer_contact(quality, force):
    forces = {int(r['frame_index']): r for r in force}
    labels, values, dark = {}, {}, {}
    for row in quality:
        i = int(row['frame_index'])
        dark[i] = (row.get('non_informative') == '1' or
                   'non_informative_image' in row.get('rejection_reasons', '').split(';'))
        f = forces.get(i, {})
        try:
            value = float(f['contact_force_norm_mean_n'])
            valid = int(f.get('contact_sample_count') or 0) > 0 and math.isfinite(value) and value >= 0
        except (ValueError, KeyError, TypeError):
            value, valid = float('nan'), False
        valid = valid and not row.get('image_error')
        values[i] = value
        labels[i] = 1 if valid else -1
    run = []
    def finish():
        anchors = [j for j, i in enumerate(run) if labels[i] != -1 and values[i] <= 1.5]
        if anchors:
            for i in run[anchors[0]:anchors[-1]+1]:
                if labels[i] != -1:
                    labels[i] = 0
    previous = None
    for row in quality:
        i = int(row['frame_index'])
        # Invalid observations and missing acquisition indices break inference.
        if not dark[i] or labels[i] == -1 or (previous is not None and i != previous+1):
            finish(); run = []
        if dark[i] and labels[i] != -1:
            run.append(i)
        previous = i
    finish()
    return labels

def session_contact(session, force_path=None):
    session = Path(session)
    return infer_contact(rows(session/'quality_control/frame_quality.csv'),
                         rows(force_path or session/'force_sensor/force_by_frame.csv'))

def summary(labels):
    return {'policy': POLICY, 'counts': {str(v): sum(x == v for x in labels.values()) for v in (-1, 0, 1)}}

def update_session(session):
    session = Path(session)
    path = session/'quality_control/frame_quality.csv'
    quality = rows(path)
    if not quality:
        raise ValueError(f'No quality rows: {path}')
    labels = session_contact(session)
    fields = [k for k in quality[0] if k not in ('non_informative', 'contact')]+['contact']
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in quality:
            row.pop('non_informative', None)
            row['contact'] = labels[int(row['frame_index'])]
            writer.writerow(row)
    temp.replace(path)
    path = session/'quality_control/summary.json'
    data = json.loads(path.read_text()) if path.exists() else {}
    data['contact_labeling'] = summary(labels)
    path.write_text(json.dumps(data, indent=2)+'\n')
    return labels

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='+', type=Path)
    for session in parser.parse_args().sessions:
        print(session.name, summary(update_session(session))['counts'])
