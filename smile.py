from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


IMAGE_SIZE = 48
CLASS_NAMES = ("No smile", "Smile")
WEIGHTS = Path("results/smile_cnn.pt")


def make_face_detector():
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(xml))
    if detector.empty():
        raise RuntimeError(f"Cannot load face cascade: {xml}")
    return detector


def detect_faces(gray, detector):
    # Downscale large video frames for detection, then map boxes back.
    scale = min(1.0, 640 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale < 1 else gray
    boxes = detector.detectMultiScale(
        cv2.equalizeHist(small), scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
    )
    return [tuple(round(int(value) / scale) for value in box) for box in boxes]


def crop_face(gray, box):
    return cv2.resize(padded_face(gray, box), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def padded_face(gray, box):
    x, y, width, height = box
    pad = round(0.12 * max(width, height))
    h, w = gray.shape
    return gray[max(0, y - pad):min(h, y + height + pad),
                max(0, x - pad):min(w, x + width + pad)]


def face_tensor(faces):
    return torch.from_numpy(np.ascontiguousarray(faces)).unsqueeze(1).float().div_(255)


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SmileCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            conv_block(32, 64),
            nn.AvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, len(CLASS_NAMES)),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def load_model(path, device):
    model = SmileCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()
