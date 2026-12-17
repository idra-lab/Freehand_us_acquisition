"""Contact inference in exported frame order, reset for each episode."""
import math

import numpy as np
from PIL import Image

POLICY = {
    'version': 4, 'method': 'last_low_force_ultrasound_reference',
    'force_field': 'contact_force_norm_mean_n', 'force_threshold_n': 1.5,
    'missing_force': 'use preceding valid contact for bounded gaps within the same episode',
    'grid': [4, 4], 'dark_pixel_max': 20, 'similarity_factor': 12,
}
DOC = """
## Contact annotation

`observation.meta.contact` uses the compensated mean force magnitude and the
exported ultrasound image. A valid force at or below 1.5 N sets contact to 0
and refreshes the reference image. At higher force, contact stays 0 while the
image matches the most recent low-force reference. The first mismatch sets
contact to 1 and clears the reference. Missing or invalid force clears the reference. A consecutive run of unknown
labels bounded by valid labels in the same episode inherits the preceding
contact label. Leading and trailing unknown runs stay -1.
Each episode starts without a reference.

The comparison uses a 4 by 4 grid over the full grayscale image. In each
tile the ratio is (pixels at or below 20 + 1) / (pixels above 20 + 1).
Each tile's ratio must stay within a factor of 12 of its reference value.
"""

def image_signature(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    dark = np.asarray(image.convert('L')) <= POLICY['dark_pixel_max']
    ratios = []
    for band in np.array_split(dark, min(4, dark.shape[0]), axis=0):
        for tile in np.array_split(band, min(4, dark.shape[1]), axis=1):
            count = np.count_nonzero(tile)
            ratios.append((count + 1) / (tile.size - count + 1))
    return np.log(ratios)


def force_class(force):
    try:
        value = float(force['contact_force_norm_mean_n'])
        count = int(force.get('contact_sample_count') or 0)
    except (KeyError, ValueError, TypeError):
        return -1
    if count <= 0 or not math.isfinite(value) or value < 0:
        return -1
    return int(value > POLICY['force_threshold_n'])


def right_neighbors(classes):
    """For missing runs, the next valid force class in this episode, or -1.

    Missing force clears the image reference, so the first valid contact
    after a run is determined by its force class alone.
    """
    upcoming = -1
    neighbors = {}
    for index in range(len(classes) - 1, -1, -1):
        if classes[index] == -1:
            neighbors[index] = upcoming
        else:
            upcoming = classes[index]
    return neighbors


class ExportContact:
    def __init__(self):
        self.reference = None
        self.last_valid = None

    def label(self, force, image, right_neighbor=-1):
        value = force_class(force)
        if value == -1:
            self.reference = None
            return self.last_valid if self.last_valid is not None and right_neighbor in (0, 1) else -1
        self.last_valid = self._valid_label(value, image)
        return self.last_valid

    def _valid_label(self, value, image):
        if value == 0:
            self.reference = image_signature(image)
            return 0
        if self.reference is not None:
            current = image_signature(image)
            if (current.shape == self.reference.shape and
                    np.max(np.abs(current - self.reference)) <= math.log(POLICY['similarity_factor'])):
                return 0
            self.reference = None
        return 1
