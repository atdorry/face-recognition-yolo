"""
simple_facerec.py
-----------------
Face recognition engine with live enrollment and encoding cache.
"""

import os
import pickle
import time
import logging
from collections import defaultdict

import cv2
import numpy as np
import face_recognition

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS  = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGES_PER_PERSON = 5
MATCH_THRESHOLD       = 0.45
AMBIGUITY_THRESHOLD   = 0.50


class SimpleFacerec:
    """
    Face recognition engine with pickle cache and live enrollment.

    Folder structure expected:
        images/
          PersonA/  photo1.jpg  photo2.jpg …
          PersonB/  photo1.jpg …
    """

    def __init__(
        self,
        frame_resizing: float = 0.25,
        cache_file: str = "face_encodings_cache.pkl",
    ):
        self.known_face_encodings: list  = []
        self.known_face_names: list[str] = []
        self.frame_resizing              = frame_resizing
        self.cache_file                  = cache_file
        self.images_path: str | None     = None

    # ── Cache ──────────────────────────────────────────────────────────────────

    def _count_images(self, directory: str) -> int:
        count = 0
        for _, _, files in os.walk(directory):
            count += sum(1 for f in files if f.lower().endswith(SUPPORTED_EXTENSIONS))
        return count

    def _load_cache(self, images_path: str, file_count: int) -> bool:
        if not os.path.exists(self.cache_file):
            return False
        try:
            with open(self.cache_file, "rb") as f:
                data = pickle.load(f)
            if data.get("images_path") == images_path and data.get("dataset_size") == file_count:
                self.known_face_encodings = data["encodings"]
                self.known_face_names     = data["names"]
                logger.info("Cache hit — %d encoding(s) loaded.", len(self.known_face_names))
                return True
            logger.info("Cache miss — re-encoding (cached: %s, current: %d).",
                        data.get("dataset_size"), file_count)
        except Exception as e:
            logger.warning("Cache read error (%s) — re-encoding.", e)
        return False

    def _save_cache(self, images_path: str | None = None, file_count: int = 0) -> None:
        path = images_path or self.images_path or ""
        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump({
                    "images_path":  path,
                    "dataset_size": file_count,
                    "encodings":    self.known_face_encodings,
                    "names":        self.known_face_names,
                }, f)
            logger.info("Cache saved (%d encoding(s)).", len(self.known_face_names))
        except Exception as e:
            logger.warning("Could not save cache: %s", e)

    # ── Loading ────────────────────────────────────────────────────────────────

    def load_encoding_images(self, images_path: str, force_reload: bool = False) -> None:
        """Load face encodings from *images_path*, using cache when valid."""
        if not os.path.isdir(images_path):
            raise FileNotFoundError(f"Image directory not found: '{images_path}'")

        self.images_path = images_path
        file_count       = self._count_images(images_path)

        if not force_reload and self._load_cache(images_path, file_count):
            return

        logger.info("Encoding images in '%s'…", images_path)
        start = time.time()

        person_images: dict[str, list[str]] = defaultdict(list)
        for root, _, files in os.walk(images_path):
            person = os.path.basename(root)
            if os.path.abspath(root) == os.path.abspath(images_path):
                continue
            for f in sorted(files):
                if f.lower().endswith(SUPPORTED_EXTENSIONS):
                    person_images[person].append(os.path.join(root, f))

        logger.info("Found %d person(s).", len(person_images))
        encoded = skipped = 0
        total   = sum(min(len(p), MAX_IMAGES_PER_PERSON) for p in person_images.values())

        for person, paths in person_images.items():
            for img_path in paths[:MAX_IMAGES_PER_PERSON]:
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        skipped += 1
                        continue
                    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    encs = face_recognition.face_encodings(rgb)
                    if not encs:
                        skipped += 1
                        continue
                    self.known_face_encodings.append(encs[0])
                    self.known_face_names.append(person)
                    encoded += 1
                    pct = encoded / max(total, 1) * 100
                    bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
                    print(f"  [{bar}] {pct:5.1f}%  {encoded}/{total}", end="\r")
                except Exception as e:
                    logger.warning("Error on '%s': %s", img_path, e)
                    skipped += 1

        print()
        logger.info("Done — %d encoded, %d skipped, %.2fs.",
                    encoded, skipped, time.time() - start)
        self._save_cache(images_path, file_count)

    # ── Live enrollment ────────────────────────────────────────────────────────

    def add_face_encoding(self, face_bgr: np.ndarray, person_name: str) -> tuple[bool, str]:
        """
        Enroll a new face at runtime — recognised immediately, persisted to cache.
        """
        if face_bgr is None or face_bgr.size == 0:
            return False, "Empty face image provided."
        try:
            rgb  = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            encs = face_recognition.face_encodings(rgb)
            if not encs:
                return False, "No face detected in the image."
            self.known_face_encodings.append(encs[0])
            self.known_face_names.append(person_name)
            logger.info("Enrolled '%s'. Total known: %d.", person_name, len(self.known_face_names))
            self._save_cache()
            return True, f"'{person_name}' enrolled successfully."
        except Exception as e:
            return False, f"Enrollment error: {e}"

    # ── Detection ──────────────────────────────────────────────────────────────

    def detect_known_faces(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, list[str], list[float]]:
        """
        Detect and identify all faces in *frame*.

        Returns:
            face_locations : (N, 4) int array — (top, right, bottom, left)
            face_names     : N strings
            confidences    : N floats 0.0–1.0
        """
        if not self.known_face_encodings:
            return np.array([]), [], []

        small     = cv2.resize(frame, (0, 0), fx=self.frame_resizing, fy=self.frame_resizing)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        locations = face_recognition.face_locations(rgb_small)
        encodings = face_recognition.face_encodings(rgb_small, locations)

        face_names:  list[str]   = []
        confidences: list[float] = []

        for enc in encodings:
            distances     = face_recognition.face_distance(self.known_face_encodings, enc)
            best_idx      = int(np.argmin(distances))
            best_dist     = float(distances[best_idx])
            confidence    = round(1.0 - best_dist, 2)
            close_matches = int(np.sum(distances < AMBIGUITY_THRESHOLD))

            if best_dist < MATCH_THRESHOLD and close_matches == 1:
                name = self.known_face_names[best_idx]
            else:
                name       = "Unknown"
                confidence = 0.0

            face_names.append(name)
            confidences.append(confidence)

        locs_arr = np.array(locations, dtype=float)
        if locs_arr.size:
            locs_arr /= self.frame_resizing

        return locs_arr.astype(int), face_names, confidences
