"""Local face gallery and the decision who is in front of the camera.

Samples are 128-number dlib encodings, not images. They are stored in `data/`,
which Git ignores.
"""

import json
import os
from pathlib import Path

import numpy as np

MAX_SAMPLES = 10
CHECK_INTERVAL = 0.7    # seconds between two comparisons
CONFIRM_COUNT = 2       # equal results in a row before the state changes
RESULT_MAX_AGE = 5.0    # a confirmed match expires without a fresh result

CHECKING = "CHECKING"
MATCH = "MATCH"
UNKNOWN = "UNKNOWN"


class FaceGallery:
    """Stores the face samples of all local profiles in one JSON file."""

    def __init__(self, path="data/face_gallery.json"):
        self.path = Path(path)
        self.samples = self._load()

    def _load(self):
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            samples = {
                str(name): [np.asarray(item, dtype=np.float64) for item in items]
                for name, items in raw.items() if items
            }
            if any(item.shape != (128,) or not np.isfinite(item).all()
                   for items in samples.values() for item in items):
                raise ValueError("unexpected sample format")
            return samples
        except (OSError, ValueError, TypeError, AttributeError) as error:
            broken = self.path.with_suffix(".broken.json")
            print(f"[FACE] Gallery unreadable ({error}). Moved to {broken}; please register again.")
            os.replace(self.path, broken)
            return {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(
            {name: [item.tolist() for item in items] for name, items in self.samples.items()}
        ) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)

    def has(self, name):
        return bool(self.samples.get(name))

    def add(self, name, encodings):
        """Append samples and keep the newest ones."""
        merged = self.samples.get(name, []) + [np.asarray(e, dtype=np.float64) for e in encodings]
        self.samples[name] = merged[-MAX_SAMPLES:]
        self._save()

    def remove(self, name):
        if self.samples.pop(name, None) is not None:
            self._save()

    def nearest(self, encoding):
        """Return the closest profile and its distance, or (None, None)."""
        best_name, best_distance = None, None
        for name, items in self.samples.items():
            distance = float(np.min(np.linalg.norm(np.stack(items) - encoding, axis=1)))
            if best_distance is None or distance < best_distance:
                best_name, best_distance = name, distance
        return best_name, best_distance


def consistent_samples(encodings, tolerance):
    """True if all samples belong to one person (compared with the first one)."""
    if not encodings:
        return False
    first = np.asarray(encodings[0])
    return all(np.linalg.norm(np.asarray(item) - first) <= tolerance for item in encodings[1:])


class FaceVerifier:
    """Compares the live face with the gallery without blocking the display."""

    def __init__(self, gallery, tolerance=0.5):
        self.gallery = gallery
        self.tolerance = tolerance
        self.encode = None  # callable(crop, face_location) -> Future
        self._pending = None
        self.reset()

    def reset(self):
        """Forget the current face. Results that are still running are dropped."""
        self.state = CHECKING
        self.name = None
        self.distance = None
        self._pending = None
        self._candidate = None
        self._streak = 0
        self._last_submit = 0.0
        self._last_result = 0.0

    def confirm(self, name, now):
        """Accept a face that has just been registered."""
        self.reset()
        self.state, self.name = MATCH, name
        self._last_submit = self._last_result = now

    def update(self, crop, location, now):
        if self._pending is not None and self._pending.done():
            encoding = self._pending.result()
            self._pending = None
            if encoding is not None:
                self._accept(encoding, now)
        if self.state != CHECKING and now - self._last_result > RESULT_MAX_AGE:
            self.state, self.name, self.distance = CHECKING, None, None
            self._candidate, self._streak = None, 0
        if (self._pending is None and self.encode is not None and crop is not None
                and now - self._last_submit >= CHECK_INTERVAL):
            self._last_submit = now
            self._pending = self.encode(crop, location)

    def _accept(self, encoding, now):
        name, distance = self.gallery.nearest(encoding)
        if distance is None or distance > self.tolerance:
            name = None
        self._last_result = now
        self.distance = distance
        candidate = (name,)
        self._streak = self._streak + 1 if candidate == self._candidate else 1
        self._candidate = candidate
        if self._streak >= CONFIRM_COUNT:
            self.name = name
            self.state = MATCH if name else UNKNOWN
