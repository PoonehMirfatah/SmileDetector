from pathlib import Path

import torch
from torch import nn

from smile import WEIGHTS, SmileCNN, conv_block


MODEL_NAMES = {
    "baseline": "Original CNN",
    "deep": "Deeper CNN",
    "mouth": "Face + Mouth CNN",
    "aligned": "Aligned Face + Mouth CNN",
}


class DeeperSmileCNN(SmileCNN):
    def __init__(self):
        super().__init__()
        # Refine the 6 x 6 features once more before averaging them.
        self.features.insert(3, nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        ))


def mouth_crop(images):
    # Coordinates refer to the shared 48 x 48 face crop.
    return images[..., 23:47, 8:40]


class MouthSmileCNN(SmileCNN):
    def __init__(self):
        super().__init__()
        self.mouth_features = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            nn.AvgPool2d(2),
        )
        self.classifier[1] = nn.Linear(64 * 3 * 3 + 32 * 3 * 4, 64)

    def forward(self, images):
        face = self.features(images).flatten(1)
        mouth = self.mouth_features(mouth_crop(images)).flatten(1)
        return self.classifier(torch.cat((face, mouth), dim=1))


def build_model(name):
    return {"baseline": SmileCNN, "deep": DeeperSmileCNN, "mouth": MouthSmileCNN, "aligned": MouthSmileCNN}[name]()


def variant_weights(name):
    return WEIGHTS if name == "baseline" else Path("results/experiments") / name / WEIGHTS.name


def load_variant(name, path, device):
    model = build_model(name).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()
