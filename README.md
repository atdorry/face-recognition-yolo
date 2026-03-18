# 🎭 Face Recognition + Gender + Object & Animal Detection

A real-time multi-pipeline detection system combining face recognition, gender classification, and YOLOv8-based object/animal/person detection — all running simultaneously in a single live camera feed.

Any unrecognised person is flagged as "Unknown" and their face is automatically cropped and saved to `unknown_faces/` with a timestamp — making it suitable for both **attendance tracking** and **security monitoring**.

---

## ✨ Features

- ✅ **Face recognition** — identifies known individuals by name with confidence %
- ✅ **Gender classification** — CNN-based Female/Male label per face with temporal smoothing
- ✅ **YOLOv8 object detection** — detects animals, persons, and everyday objects
- ✅ **Live face enrollment** — add a new person from the running camera, recognised instantly
- ✅ Unknown face detection + automatic cropped image saving
- ✅ Automatic attendance logging with timestamps
- ✅ Full Tkinter GUI with colour-coded detection legend
- ✅ CSV attendance export
- ✅ CLI mode with G key to toggle detection pipeline

---

## 🔍 Detection Pipelines

### Pipeline 1 — Always On
| Source | What it detects | Colour |
|--------|----------------|--------|
| `face_recognition` | Known individuals (by name) | 🟢 Green |
| `face_recognition` | Unknown individuals | 🔵 Blue |

### Pipeline 2 — Toggled On/Off
| Source | What it detects | Colour |
|--------|----------------|--------|
| `GenderClassifier` | Female / Male label on each face | Pink / Amber |
| `YoloDetector` | Animals (bird, cat, dog, horse…) | 🟡 Cyan-yellow |
| `YoloDetector` | Persons (YOLO) | 🟠 Orange |
| `YoloDetector` | Other objects | 🟢 Green |

### YOLO Animal Classes (COCO)
Bird, Cat, Dog, Horse, Sheep, Cow, Elephant, Bear, Zebra, Giraffe

---

## 📁 Project Structure

```
face-recognition-yolo/
│
├── gui.py                  # Tkinter GUI — main entry point
├── main_video.py           # Dual-pipeline system + CLI mode
├── simple_facerec.py       # Face recognition engine with cache + enrollment
├── gender_classifier.py    # GenderCNN model + training + inference
├── yolo_detector.py        # YOLOv8 wrapper with draw() helper
│
├── yolov8n.pt              # YOLOv8 nano weights (pretrained on COCO-80)
│
├── images/                 # 📂 One subfolder per known person
│   └── John_Doe/
│       └── photo.jpg
│
├── gender/
│   ├── Training/           # Gender training data (female/ male/)
│   └── Validation/         # Gender validation data
│
├── unknown_faces/          # Auto-created — cropped unknown faces
├── screenshots/            # Auto-created — CLI screenshots
├── gender_model.pth        # Trained gender model
├── face_encodings_cache.pkl
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Clone & install

```bash
git clone https://github.com/atdorry/face-recognition-yolo.git
cd face-recognition-yolo
pip install -r requirements.txt
```

### 2. Add reference face images

```
images/
  YourName/
    photo1.jpg
```

### 3. Train the gender model (optional)

```bash
python gender_classifier.py
```

### 4. Launch

```bash
python gui.py      # GUI mode
python main_video.py   # CLI mode
```

---

## ⌨️ CLI Controls

| Key | Action |
|-----|--------|
| `Q` | Quit and save CSV |
| `G` | Toggle gender + YOLO detection |
| `S` | Save screenshot |
| `R` | Reload known faces |

---

## 📦 Requirements

```
face_recognition
opencv-python
numpy
Pillow
torch
torchvision
ultralytics
```

---

## 📄 License

MIT License

---

## 👤 Author

**Abdelrahman Tamer Dorry**
AI Engineering Student — Galala University
[LinkedIn](https://www.linkedin.com/in/abdelrahman-dorry) · [GitHub](https://github.com/atdorry)
