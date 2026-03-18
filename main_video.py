"""
main_video.py
-------------
FaceRecognitionSystem — dual-pipeline detection engine.

Pipeline 1 (always on):
    face_recognition → identifies known people by name

Pipeline 2 (toggleable via GUI or G key):
    GenderClassifier → male / female label on each face
    YoloDetector     → animals, persons, and objects via YOLOv8

Run directly for CLI mode:
    python main_video.py

Controls (CLI):
    Q — quit and save attendance CSV
    G — toggle gender + YOLO classification
    S — screenshot
    R — reload known faces
"""

import csv
import datetime
import os
import time

import cv2

from simple_facerec import SimpleFacerec
from gender_classifier import GenderClassifier
from yolo_detector import YoloDetector, COLOR_ANIMAL, COLOR_PERSON, COLOR_OBJECT

# ── Configuration ──────────────────────────────────────────────────────────────
IMAGES_DIR            = "images"
UNKNOWN_DIR           = "unknown_faces"
SCREENSHOT_DIR        = "screenshots"
UNKNOWN_SAVE_INTERVAL = 5

COLOR_KNOWN   = (0, 200, 80)
COLOR_UNKNOWN = (0, 60, 220)
COLOR_FEMALE  = (210, 90, 200)
COLOR_MALE    = (200, 140, 40)
FONT          = cv2.FONT_HERSHEY_DUPLEX


def _open_camera() -> cv2.VideoCapture:
    """Try DirectShow first (better on Windows), fall back to default."""
    for backend in [cv2.CAP_DSHOW, None]:
        cap = cv2.VideoCapture(0, backend) if backend else cv2.VideoCapture(0)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                label = "DirectShow" if backend else "default"
                print(f"✓ Camera opened ({label} backend).")
                return cap
            cap.release()
    print("[ERROR] Could not open camera.")
    return cv2.VideoCapture(0)   # return an un-opened cap so callers can check


class FaceRecognitionSystem:
    """
    Dual-pipeline detection system:
      - Pipeline 1 : face_recognition → known-person identification
      - Pipeline 2 : GenderClassifier + YoloDetector (toggled on/off)

    Exported as `face_system` for gui.py.
    """

    def __init__(self):
        os.makedirs(UNKNOWN_DIR,    exist_ok=True)
        os.makedirs(SCREENSHOT_DIR, exist_ok=True)

        # ── Pipeline 1 — face recognition ─────────────────────────────────────
        self.facerec = SimpleFacerec(frame_resizing=0.25)
        self.facerec.load_encoding_images(IMAGES_DIR)

        # ── Camera ────────────────────────────────────────────────────────────
        self.cap = _open_camera()

        # ── Pipeline 2 — gender + YOLO ────────────────────────────────────────
        try:
            self.gender_clf = GenderClassifier()
        except Exception as e:
            print(f"[Warning] Gender classifier unavailable: {e}")
            self.gender_clf = None

        try:
            self.yolo = YoloDetector()
        except Exception as e:
            print(f"[Warning] YOLO detector unavailable: {e}")
            self.yolo = None

        # ── State ──────────────────────────────────────────────────────────────
        self.attendance : list[dict] = []
        self.seen_names : set[str]   = set()
        self.is_running              = False
        self.is_classifying          = False
        self._last_unknown_save      = 0.0

        # Current frame snapshot for live enrollment
        self._current_frame     = None
        self._current_locations = []
        self._current_names     : list[str] = []

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start_recognition(self) -> None:
        self.attendance.clear()
        self.seen_names.clear()
        self.is_running = True

    def stop_recognition(self) -> None:
        self.is_running     = False
        self.is_classifying = False

    def start_classification(self) -> tuple[bool, str]:
        """Enable Pipeline 2. Requires both gender model and YOLO to be loaded."""
        if self.gender_clf is None or not self.gender_clf.model_loaded:
            return False, (
                "Gender model not loaded.\n"
                "Train it with:  python gender_classifier.py"
            )
        if self.yolo is None or not self.yolo.model_loaded:
            return False, "YOLO model not loaded. Check yolov8n.pt is present."
        self.is_classifying = True
        return True, "Classification started (Gender + YOLO)."

    def stop_classification(self) -> tuple[bool, str]:
        self.is_classifying = False
        if self.gender_clf:
            self.gender_clf.clear_prediction_history()
        return True, "Classification stopped."

    def cleanup(self) -> None:
        self.cap.release()
        cv2.destroyAllWindows()

    # ── Frame processing ───────────────────────────────────────────────────────

    def process_frame(self) -> tuple:
        """
        Capture one frame and run both detection pipelines.

        Returns:
            (annotated_frame, attendance_list)
            frame is None if recognition is stopped or camera fails.
        """
        if not self.is_running or not self.cap.isOpened():
            return None, self.attendance

        ret, frame = self.cap.read()
        if not ret:
            return None, self.attendance

        # ── Pipeline 1: face recognition ──────────────────────────────────────
        face_locations, face_names, confidences = \
            self.facerec.detect_known_faces(frame)

        # Snapshot for live enrollment
        self._current_frame     = frame.copy()
        self._current_locations = face_locations.tolist() if len(face_locations) else []
        self._current_names     = list(face_names)

        for loc, name, conf in zip(face_locations, face_names, confidences):
            top, right, bottom, left = loc
            color = COLOR_KNOWN if name != "Unknown" else COLOR_UNKNOWN

            # Gender label (Pipeline 2)
            gender_text = ""
            if self.is_classifying and self.gender_clf and self.gender_clf.model_loaded:
                crop = frame[top:bottom, left:right]
                gender, gconf = self.gender_clf.classify_gender(crop, face_id=name)
                if gender != "Unknown":
                    gender_text = f"{gender}  {int(gconf*100)}%"
                    color = COLOR_FEMALE if gender == "Female" else COLOR_MALE

            # Bounding box
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # Name label above box
            name_label = f"{name}  {int(conf*100)}%" if name != "Unknown" else "Unknown"
            (nw, nh), _ = cv2.getTextSize(name_label, FONT, 0.6, 1)
            cv2.rectangle(frame, (left, top - nh - 12), (left + nw + 10, top), color, -1)
            cv2.putText(frame, name_label, (left + 5, top - 5),
                        FONT, 0.6, (255, 255, 255), 1)

            # Gender label below box
            if gender_text:
                (gw, gh), _ = cv2.getTextSize(gender_text, FONT, 0.55, 1)
                cv2.rectangle(frame, (left, bottom),
                              (left + gw + 10, bottom + gh + 12), color, -1)
                cv2.putText(frame, gender_text, (left + 5, bottom + gh + 4),
                            FONT, 0.55, (255, 255, 255), 1)

            self._log_attendance(name)

        self._save_unknown_faces(frame, face_locations, face_names)

        # ── Pipeline 2: YOLO detection ────────────────────────────────────────
        if self.is_classifying and self.yolo and self.yolo.model_loaded:
            detections = self.yolo.detect(frame, conf_threshold=0.5)
            self.yolo.draw(frame, detections)

        return frame, self.attendance

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _log_attendance(self, name: str) -> None:
        if name == "Unknown" or name in self.seen_names:
            return
        self.seen_names.add(name)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.attendance.append({"name": name, "time": ts})
        print(f"  ✅  {name} present at {ts}")

    def _save_unknown_faces(self, frame, locations, names) -> None:
        now = time.time()
        if now - self._last_unknown_save < UNKNOWN_SAVE_INTERVAL:
            return
        for loc, name in zip(locations, names):
            if name != "Unknown":
                continue
            top, right, bottom, left = loc
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(UNKNOWN_DIR, f"unknown_{ts}.jpg")
            cv2.imwrite(path, crop)
        self._last_unknown_save = now

    # ── Live enrollment ────────────────────────────────────────────────────────

    def take_manual_screenshot(self, person_name: str) -> tuple[bool, str]:
        """
        Save detected face(s) from the current frame and enroll immediately.
        The new person is recognised without restarting.
        """
        person_name = person_name.strip()
        if not person_name:
            return False, "Please enter a valid name."
        if self._current_frame is None:
            return False, "No frame available. Start recognition first."
        if not self._current_locations:
            return False, "No face detected in the current frame."

        person_dir = os.path.join(IMAGES_DIR, person_name)
        os.makedirs(person_dir, exist_ok=True)

        ts        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        saved     = 0
        last_crop = None

        for idx, loc in enumerate(self._current_locations):
            top, right, bottom, left = loc
            crop = self._current_frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            suffix   = f"_face{idx+1}" if len(self._current_locations) > 1 else ""
            filepath = os.path.join(person_dir, f"{person_name}_{ts}{suffix}.jpg")
            cv2.imwrite(filepath, crop)
            saved    += 1
            last_crop = crop

        if saved == 0:
            return False, "Could not save any face crops."

        ok, msg = self.facerec.add_face_encoding(last_crop, person_name)
        if not ok:
            return False, f"Image saved but enrollment failed: {msg}"

        return True, f"'{person_name}' saved & enrolled — recognised immediately!"

    # ── Export ─────────────────────────────────────────────────────────────────

    def export_attendance(self) -> tuple[bool, str]:
        """Export attendance to a timestamped CSV file."""
        if not self.attendance:
            return False, "No attendance records to export."
        try:
            ts    = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
            fname = f"attendance_{ts}.csv"
            with open(fname, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Name", "Time"])
                for r in self.attendance:
                    writer.writerow([r["name"], r["time"]])
            return True, f"Attendance saved to {fname}"
        except Exception as e:
            return False, f"Export failed: {e}"


# ── Shared instance for GUI ────────────────────────────────────────────────────
face_system = FaceRecognitionSystem()
__all__     = ["face_system"]


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    WINDOW = "Face+Gender+YOLO — Q:quit  G:toggle  S:screenshot  R:reload"
    face_system.start_recognition()

    fps_start = time.time()
    fps_count = fps_disp = 0

    gender_loaded = face_system.gender_clf and face_system.gender_clf.model_loaded
    yolo_loaded   = face_system.yolo and face_system.yolo.model_loaded

    print(f"\n{'─'*60}")
    print("  Face + Gender + Object/Animal Detection System")
    print(f"  Known faces   : {len(face_system.facerec.known_face_names)}")
    print(f"  Gender model  : {'✓ loaded' if gender_loaded else '✗ not found'}")
    print(f"  YOLO model    : {'✓ loaded' if yolo_loaded else '✗ not found'}")
    print(f"{'─'*60}")
    print("  Q → quit  G → toggle detection  S → screenshot  R → reload")
    print(f"{'─'*60}\n")

    try:
        while True:
            frame, attendance = face_system.process_frame()
            if frame is None:
                break

            fps_count += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                fps_disp  = fps_count / elapsed
                fps_count = 0
                fps_start = time.time()

            status = "ON" if face_system.is_classifying else "OFF"
            h, w   = frame.shape[:2]
            cv2.putText(frame,
                        f"FPS:{fps_disp:.0f}  Present:{len(attendance)}  Detection:{status}",
                        (8, 26), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("g"):
                if face_system.is_classifying:
                    face_system.stop_classification()
                    print("  Detection OFF")
                else:
                    ok, msg = face_system.start_classification()
                    print(f"  Detection {'ON' if ok else 'failed: ' + msg}")
            elif key == ord("s"):
                ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                path = os.path.join(SCREENSHOT_DIR, f"screenshot_{ts}.jpg")
                cv2.imwrite(path, frame)
                print(f"  📸 Screenshot → {path}")
            elif key == ord("r"):
                print("  🔄 Reloading faces…")
                face_system.facerec.load_encoding_images(IMAGES_DIR, force_reload=True)

    finally:
        face_system.stop_recognition()
        face_system.cleanup()
        ok, msg = face_system.export_attendance()
        print(f"\n  {'📋' if ok else '⚠️ '}  {msg}")
