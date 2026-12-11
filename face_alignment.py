from itertools import product
import math
from pathlib import Path

import cv2

from smile import IMAGE_SIZE, crop_face, padded_face


DETECTION_SIZE = 96
TARGET_EYE_CENTER = (24, 19)
TARGET_EYE_DISTANCE = 16


class FaceAligner:
    def __init__(self):
        xml = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
        self.detector = cv2.CascadeClassifier(str(xml))
        if self.detector.empty():
            raise RuntimeError(f"Cannot load eye cascade: {xml}")

    def find_eye_pair(self, face):
        # Limit the search to the upper face and look for one eye on each side.
        top, left = 7, 5
        roi = cv2.equalizeHist(face[top:61, left:91])
        boxes = self.detector.detectMultiScale(roi, scaleFactor=1.08, minNeighbors=3,
                                               minSize=(11, 11), maxSize=(40, 40))
        centers = [(float(x + left + w / 2), float(y + top + h / 2)) for x, y, w, h in boxes]
        left_eyes = [p for p in centers if 14 <= p[0] <= 45]
        right_eyes = [p for p in centers if 51 <= p[0] <= 82]
        candidates = []
        for first, second in product(left_eyes, right_eyes):
            dx, dy = second[0] - first[0], second[1] - first[1]
            angle = math.degrees(math.atan2(dy, dx))
            distance = math.hypot(dx, dy)
            if 25 <= distance <= 52 and abs(angle) <= 25:
                # Prefer plausible eye positions when the cascade returns extra boxes.
                score = math.dist(first, (32, 38)) + math.dist(second, (63, 38))
                candidates.append((score, first, second))
        if not candidates:
            return None
        _, first, second = min(candidates)
        return first, second

    def align(self, gray, box):
        face = cv2.resize(padded_face(gray, box), (DETECTION_SIZE, DETECTION_SIZE))
        eyes = self.find_eye_pair(face)
        if eyes is None:
            return crop_face(gray, box), None
        first, second = eyes
        dx, dy = second[0] - first[0], second[1] - first[1]
        center = ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)
        angle = math.degrees(math.atan2(dy, dx))
        scale = TARGET_EYE_DISTANCE / math.hypot(dx, dy)
        transform = cv2.getRotationMatrix2D(center, angle, scale)
        transform[0, 2] += TARGET_EYE_CENTER[0] - center[0]
        transform[1, 2] += TARGET_EYE_CENTER[1] - center[1]
        aligned = cv2.warpAffine(face, transform, (IMAGE_SIZE, IMAGE_SIZE), borderMode=cv2.BORDER_REPLICATE)
        return aligned, eyes
