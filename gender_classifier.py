"""
gender_classifier.py
--------------------
Gender classification using a custom PyTorch CNN.

Architecture: 4 convolutional blocks (Conv → BN → ReLU → MaxPool)
              followed by 3 fully connected layers.
Input size  : 224 × 224 RGB
Output      : Binary — "Female" / "Male"

Training:
    python gender_classifier.py

Inference:
    from gender_classifier import GenderClassifier
    gc = GenderClassifier()
    gender, confidence = gc.classify_gender(face_bgr_image)
"""

import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ── Model ──────────────────────────────────────────────────────────────────────

class GenderCNN(nn.Module):
    """
    Custom CNN for binary gender classification.

    Architecture summary:
        Conv1 (3→32)   → BN → ReLU → MaxPool  →  112×112
        Conv2 (32→64)  → BN → ReLU → MaxPool  →   56×56
        Conv3 (64→128) → BN → ReLU → MaxPool  →   28×28
        Conv4 (128→256)→ BN → ReLU → MaxPool  →   14×14
        Flatten → FC(256*14*14 → 512) → Dropout → FC(512→128) → Dropout → FC(128→2)

    BatchNorm after each conv layer stabilises training and allows
    higher learning rates. Dropout (p=0.5) in the FC layers reduces
    overfitting on small datasets.
    """

    def __init__(self):
        super().__init__()

        # ── Convolutional blocks ───────────────────────────────────────────────
        self.block1 = self._make_block(3,   32)
        self.block2 = self._make_block(32,  64)
        self.block3 = self._make_block(64,  128)
        self.block4 = self._make_block(128, 256)

        self.pool    = nn.MaxPool2d(2, 2)

        # ── Classifier head ───────────────────────────────────────────────────
        # After 4 pooling layers: 224 → 112 → 56 → 28 → 14
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 14 * 14, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 2),
        )

    @staticmethod
    def _make_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.block1(x))
        x = self.pool(self.block2(x))
        x = self.pool(self.block3(x))
        x = self.pool(self.block4(x))
        return self.classifier(x)


# ── Classifier ─────────────────────────────────────────────────────────────────

# ImageNet normalisation — standard for models trained on face datasets
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

_INFERENCE_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


class GenderClassifier:
    """
    End-to-end gender classification system.

    Usage:
        gc = GenderClassifier()                    # loads model if available
        gender, conf = gc.classify_gender(face)    # face: BGR numpy array
    """

    CLASSES        = ["Female", "Male"]
    HISTORY_SIZE   = 5   # frames to average for temporal smoothing

    def __init__(self, model_path: str = "gender_model.pth"):
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model      = GenderCNN().to(self.device)
        self.model_path = model_path

        # Per-face prediction history for temporal smoothing
        self._history: dict[str, list[int]] = {}

        self.model_loaded = False

        if os.path.exists(model_path):
            try:
                self._load_model()
                self.model_loaded = True
                print(f"[GenderClassifier] Model loaded from '{model_path}' ({self.device})")
            except Exception as e:
                print(f"[GenderClassifier] Warning: could not load model — {e}")
                print("  Face recognition will still work; gender labels will be hidden.")
        else:
            print(f"[GenderClassifier] No model found at '{model_path}'.")
            print("  Train one with:  python gender_classifier.py")

    # ── Inference ──────────────────────────────────────────────────────────────

    def classify_gender(
        self,
        face_bgr: np.ndarray,
        face_id: str | None = None,
    ) -> tuple[str, float]:
        """
        Classify the gender of a face.

        Args:
            face_bgr : Cropped face image in BGR format (from OpenCV).
            face_id  : Optional string identifier for this face (enables
                       temporal smoothing — same ID across frames).

        Returns:
            (gender, confidence) — e.g. ("Male", 0.93)
            Returns ("Unknown", 0.0) on any error.
        """
        if not self.model_loaded:
            return "Unknown", 0.0

        if face_bgr is None or face_bgr.size == 0:
            return "Unknown", 0.0

        try:
            rgb    = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            tensor = _INFERENCE_TRANSFORM(rgb).unsqueeze(0).to(self.device)

            self.model.eval()
            with torch.no_grad():
                logits = self.model(tensor)
                probs  = torch.softmax(logits, dim=1)[0]
                idx    = int(torch.argmax(probs).item())
                conf   = float(probs[idx].item())

            # ── Temporal smoothing ─────────────────────────────────────────────
            if face_id is not None:
                hist = self._history.setdefault(face_id, [])
                hist.append(idx)
                if len(hist) > self.HISTORY_SIZE:
                    hist.pop(0)
                # Majority vote
                idx  = max(set(hist), key=hist.count)
                conf = float(probs[idx].item())

            return self.CLASSES[idx], round(conf, 3)

        except Exception as e:
            print(f"[GenderClassifier] classify_gender error: {e}")
            return "Unknown", 0.0

    def clear_history(self, face_id: str | None = None) -> None:
        """Clear smoothing history for one face or all faces."""
        if face_id is None:
            self._history.clear()
        else:
            self._history.pop(face_id, None)

    # ── Training ───────────────────────────────────────────────────────────────

    def train(
        self,
        train_dir:     str   = "Training",
        val_dir:       str   = "Validation",
        epochs:        int   = 25,
        batch_size:    int   = 64,
        learning_rate: float = 1e-3,
    ) -> None:
        """
        Train the CNN on a labelled image dataset.

        Expected directory structure:
            Training/
              female/  *.jpg …
              male/    *.jpg …
            Validation/
              female/  *.jpg …
              male/    *.jpg …

        The best model (highest validation accuracy) is saved automatically.

        Args:
            train_dir     : Path to training data.
            val_dir       : Path to validation data.
            epochs        : Number of full passes over the training set.
            batch_size    : Images per gradient update.
            learning_rate : Initial Adam learning rate.
        """
        print(f"\n{'='*56}")
        print("  Gender CNN — Training")
        print(f"{'='*56}")
        print(f"  Device        : {self.device}")
        print(f"  Epochs        : {epochs}")
        print(f"  Batch size    : {batch_size}")
        print(f"  Learning rate : {learning_rate}")
        print(f"{'='*56}\n")

        # ── Data loaders ───────────────────────────────────────────────────────
        train_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])
        val_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])

        train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        val_ds   = datasets.ImageFolder(val_dir,   transform=val_tf)

        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
        val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

        print(f"  Train  : {len(train_ds):,} images  |  {len(train_dl)} batches")
        print(f"  Val    : {len(val_ds):,} images  |  {len(val_dl)} batches")
        print(f"  Classes: {train_ds.classes}\n")

        # ── Optimiser & scheduler ──────────────────────────────────────────────
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.3, patience=3, min_lr=1e-7
        )

        best_val_acc = 0.0

        for epoch in range(1, epochs + 1):
            print(f"Epoch {epoch}/{epochs}  {'─'*40}")

            # ── Train ──────────────────────────────────────────────────────────
            self.model.train()
            t_loss = t_correct = t_total = 0

            for i, (imgs, labels) in enumerate(train_dl, 1):
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(imgs), labels)
                loss.backward()
                optimizer.step()

                preds      = self.model(imgs).argmax(dim=1)
                t_loss    += loss.item()
                t_correct += (preds == labels).sum().item()
                t_total   += labels.size(0)

                if i % 50 == 0 or i == len(train_dl):
                    print(f"  [{i:>4}/{len(train_dl)}]  "
                          f"loss {t_loss/i:.4f}  "
                          f"acc {100*t_correct/t_total:.1f}%", end="\r")

            # ── Validate ───────────────────────────────────────────────────────
            self.model.eval()
            v_loss = v_correct = v_total = 0

            with torch.no_grad():
                for imgs, labels in val_dl:
                    imgs, labels = imgs.to(self.device), labels.to(self.device)
                    out         = self.model(imgs)
                    v_loss     += criterion(out, labels).item()
                    v_correct  += (out.argmax(1) == labels).sum().item()
                    v_total    += labels.size(0)

            val_acc = 100 * v_correct / v_total
            print(f"\n  Train  loss {t_loss/len(train_dl):.4f}  acc {100*t_correct/t_total:.1f}%")
            print(f"  Val    loss {v_loss/len(val_dl):.4f}  acc {val_acc:.1f}%")

            scheduler.step(v_loss / len(val_dl))

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self._save_model()
                print(f"  ✅ New best — model saved  (val acc {val_acc:.1f}%)")

        print(f"\n{'='*56}")
        print(f"  Training done.  Best val acc: {best_val_acc:.1f}%")
        print(f"  Model saved to '{self.model_path}'")
        print(f"{'='*56}\n")

    # ── Persistence ────────────────────────────────────────────────────────────

    def _save_model(self) -> None:
        torch.save(
            {"model_state_dict": self.model.state_dict(), "classes": self.CLASSES},
            self.model_path,
        )

    def _load_model(self) -> None:
        ckpt = torch.load(self.model_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Gender Classification — Training Script")
    gc = GenderClassifier()
    gc.train(
        train_dir="Training",
        val_dir="Validation",
        epochs=25,
        batch_size=64,
        learning_rate=1e-3,
    )
