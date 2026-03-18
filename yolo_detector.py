"""
yolo_detector.py
----------------
YOLOv8-based object, animal, and person detector.

Uses the Ultralytics YOLOv8 nano model (yolov8n.pt) pretrained on COCO.

Detected categories:
    Persons  — class 0
    Animals  — classes 14–23 (bird, cat, dog, horse, sheep, cow,
                              elephant, bear, zebra, giraffe)
    Objects  — all other COCO classes

Detection result format:
    ((x1, y1, x2, y2), cls_id, confidence, class_name, category)
    where category is one of: "animal", "person", "object"
"""

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    _ULTRALYTICS_AVAILABLE = True
except ImportError:
    _ULTRALYTICS_AVAILABLE = False


# ── COCO class IDs ─────────────────────────────────────────────────────────────

PERSON_CLASS_ID = 0

# Animals present in COCO-80
ANIMAL_CLASS_IDS = {
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}

# Display colours (BGR)
COLOR_ANIMAL = (0,   230, 230)   # cyan-yellow
COLOR_PERSON = (30,  165, 255)   # orange
COLOR_OBJECT = (50,  200,  50)   # green

FONT = cv2.FONT_HERSHEY_DUPLEX


class YoloDetector:
    """
    Thin wrapper around YOLOv8 for real-time multi-class detection.

    Attributes:
        model_loaded : True if the model was loaded successfully.
        model_name   : Path/name of the model weights file.

    Usage:
        detector = YoloDetector()
        detections = detector.detect(frame, conf_threshold=0.5)
        annotated  = detector.draw(frame, detections)
    """

    def __init__(self, model_name: str = "yolov8n.pt"):
        self.model_name  = model_name
        self.model_loaded = False
        self.model        = None

        if not _ULTRALYTICS_AVAILABLE:
            print("[YoloDetector] ultralytics not installed.")
            print("  Install with:  pip install ultralytics")
            return

        print(f"[YoloDetector] Loading '{model_name}'…")
        try:
            self.model        = YOLO(model_name)
            self.model_loaded = True
            print(f"[YoloDetector] ✓ Model loaded — {len(self.model.names)} classes")
        except Exception as e:
            print(f"[YoloDetector] Failed to load model: {e}")

    # ── Detection ──────────────────────────────────────────────────────────────

    def detect(
        self,
        frame:          np.ndarray,
        conf_threshold: float = 0.5,
    ) -> list[tuple]:
        """
        Run YOLOv8 inference on *frame* and return filtered detections.

        Args:
            frame          : BGR image (from OpenCV).
            conf_threshold : Minimum confidence to include a detection.

        Returns:
            List of tuples:
                ((x1, y1, x2, y2), cls_id, confidence, class_name, category)

            *category* is one of "animal", "person", "object".
            Returns [] if the model is not loaded or the frame is invalid.
        """
        if not self.model_loaded or frame is None or frame.size == 0:
            return []

        try:
            results    = self.model(frame, verbose=False, conf=conf_threshold)
            detections = []

            for result in results:
                boxes = result.boxes
                names = result.names

                for box in boxes:
                    cls_id     = int(box.cls[0])
                    conf       = float(box.conf[0])
                    class_name = names[cls_id]

                    if conf < conf_threshold:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    if cls_id in ANIMAL_CLASS_IDS:
                        category = "animal"
                    elif cls_id == PERSON_CLASS_ID:
                        category = "person"
                    else:
                        category = "object"

                    detections.append(
                        ((x1, y1, x2, y2), cls_id, conf, class_name, category)
                    )

            return detections

        except Exception as e:
            print(f"[YoloDetector] Inference error: {e}")
            return []

    # ── Drawing ────────────────────────────────────────────────────────────────

    @staticmethod
    def draw(frame: np.ndarray, detections: list[tuple]) -> np.ndarray:
        """
        Annotate *frame* in-place with bounding boxes and labels.

        Colour scheme:
            Cyan-yellow  → animals
            Orange       → persons (YOLO)
            Green        → other objects

        Args:
            frame      : BGR image to annotate.
            detections : Output of detect().

        Returns:
            The annotated frame (same object as *frame*).
        """
        for (x1, y1, x2, y2), cls_id, conf, class_name, category in detections:

            if category == "animal":
                color = COLOR_ANIMAL
            elif category == "person":
                color = COLOR_PERSON
            else:
                color = COLOR_OBJECT

            label = f"{class_name.capitalize()}  {int(conf*100)}%"

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label pill above the box
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 1)
            label_y     = y1 - 10 if y1 - 10 > th + 4 else y1 + th + 10
            cv2.rectangle(frame,
                          (x1, label_y - th - 6),
                          (x1 + tw + 10, label_y + 4),
                          color, -1)
            cv2.putText(frame, label, (x1 + 5, label_y),
                        FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

        return frame
