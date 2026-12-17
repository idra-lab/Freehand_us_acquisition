"""Clarius image and probe metadata for the final LeRobot export."""

import math

PREFIX = 'observation.meta.'
DIMENSIONS = {'us_width_px': 'width', 'us_height_px': 'height'}
PROBE_FIELDS = {'probe_elements': 'elements', 'probe_pitch_um': 'pitch_um'}
DETAILS = {
    'imaging_frequency_mhz': ('MHz', 'Explicitly declared imaging frequency from session metadata, -1 if unavailable'),
    'us_width_px': ('px', 'Recorded ultrasound image width'),
    'us_height_px': ('px', 'Recorded ultrasound image height'),
    'probe_elements': ('elements', 'Element count reported by castProbeInfo'),
    'probe_pitch_um': ('um', 'Element pitch reported by castProbeInfo'),
    'us_depth_mm': ('mm', 'Displayed axial extent derived from the recorded ultrasound height and pixel spacing'),
    'pixel_spacing_mm': ('mm/pixel', 'Pixel spacing reported by the ultrasound stream'),
    'speed_of_sound_m_s': ('m/s', 'Speed of sound requested by the recorder'),
}


def probe_values(session_metadata):
    probe = (session_metadata.get('imaging_parameters') or {}).get('probe_info_from_sdk') or {}
    values = {PREFIX + name: int(probe[field]) for name, field in PROBE_FIELDS.items()
            if probe.get(field) is not None and not probe.get(field + '_varied_during_sweep')}
    declared = (session_metadata.get('imaging_parameters') or {}).get('declared_by_operator') or {}
    frequency = declared.get('imaging_frequency_mhz')
    known = isinstance(frequency, (int, float)) and not isinstance(frequency, bool)
    values[PREFIX + 'imaging_frequency_mhz'] = (
        float(frequency) if known and math.isfinite(frequency) and frequency > 0 else -1.0)
    return values


def extra_features(probe):
    keys = [PREFIX + name for name in DIMENSIONS] + list(probe)
    return {key: {'dtype': 'float32' if key == PREFIX + 'imaging_frequency_mhz' else 'int64', 'shape': (1,), 'names': [key.removeprefix(PREFIX)]}
            for key in keys}


def describe(features, stats):
    """Expose a scalar value in info.json only if it describes every exported row."""
    constants = {}
    for name, (unit, source) in DETAILS.items():
        key = PREFIX + name
        if key not in features:
            continue
        detail = features[key].setdefault('info', {})
        detail.update(units=unit, source=source)
        summary = stats[key]
        available = (name != 'speed_of_sound_m_s' or
                     stats.get(PREFIX + 'speed_of_sound_present', {}).get('min') == [1])
        if name == 'imaging_frequency_mhz':
            detail['missing_value'] = -1.0
            available = summary['min'][0] > 0
        if available and summary['min'] == summary['max']:
            value = summary['min'][0]
            detail['constant_value'] = int(value) if features[key]['dtype'] == 'int64' else value
        else:
            detail.pop('constant_value', None)
        constants[name] = detail.get('constant_value')
    return constants
