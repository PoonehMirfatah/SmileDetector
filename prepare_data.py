import argparse
from pathlib import Path, PurePosixPath
import re
import tarfile

import cv2
import numpy as np

from smile import crop_face, detect_faces, make_face_detector
from face_alignment import FaceAligner


def index_archive(archive):
    images = {}
    for member in archive.getmembers():
        match = re.fullmatch(r"file(\d+)\.jpg", PurePosixPath(member.name).name, re.I)
        if member.isfile() and match:
            image_id = int(match[1])
            if image_id in images:
                raise ValueError(f"Duplicate image ID in the archive: {image_id}")
            images[image_id] = member
    label_files = [m for m in archive.getmembers()
                   if m.isfile() and PurePosixPath(m.name).name == "labels.txt"]
    if len(label_files) != 1:
        raise ValueError("Expected one labels.txt in the official GENKI-4K archive.")
    with archive.extractfile(label_files[0]) as stream:
        rows = stream.read().decode("ascii").splitlines()
    if len(rows) != 4000 or set(images) != set(range(1, 4001)):
        raise ValueError("Expected 4000 label rows and images file0001.jpg to file4000.jpg.")
    labels = np.array([int(row.split()[0]) for row in rows], dtype=np.uint8)
    if set(labels) != {0, 1}:
        raise ValueError("Expected binary labels 0 and 1.")
    return images, labels


def prepare_dataset(archive_path, output_path, align=False):
    cv2.setNumThreads(1)
    detector = make_face_detector()
    faces, labels, ids = [], [], []
    eye_pairs = []
    aligner = FaceAligner() if align else None
    undetected = np.zeros(2, dtype=int)
    with tarfile.open(archive_path, "r:*") as archive:
        images, all_labels = index_archive(archive)
        for image_id in range(1, len(all_labels) + 1):
            label = all_labels[image_id - 1]  # Label row N belongs to file N.
            with archive.extractfile(images[image_id]) as stream:
                gray = cv2.imdecode(np.frombuffer(stream.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Cannot decode image {image_id}.")
            boxes = detect_faces(gray, detector)
            if boxes:
                # GENKI labels describe one face per picture.
                biggest = max(boxes, key=lambda box: box[2] * box[3])
                if aligner is None:
                    faces.append(crop_face(gray, biggest))
                else:
                    face, eyes = aligner.align(gray, biggest)
                    faces.append(face)
                    eye_pairs.append(eyes if eyes is not None else ((np.nan, np.nan), (np.nan, np.nan)))
                labels.append(label)
                ids.append(image_id)
            else:
                undetected[label] += 1
            if image_id % 500 == 0:
                print(f"Processed {image_id}/4000 images", flush=True)

    if set(labels) != {0, 1}:
        raise ValueError("Face detection must retain examples of both classes.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    alignment_data = {"eye_pairs": np.array(eye_pairs, dtype=np.float32)} if align else {}
    np.savez_compressed(output_path, faces=np.stack(faces), labels=labels, ids=ids,
                        raw_counts=np.bincount(all_labels, minlength=2), skipped=undetected, **alignment_data)
    print(f"Saved {len(faces)} crops to {output_path}")
    print(f"Skipped without face (no smile, smile): {undetected.tolist()}")
    if align:
        print(f"Eye pairs used: {np.isfinite(alignment_data['eye_pairs'][:, 0, 0]).sum()}/{len(faces)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare face crops from the official GENKI-4K tar.")
    parser.add_argument("--archive", type=Path, default=Path("data/genki4k.tar"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--align", action="store_true", help="Normalize eye positions before saving face crops")
    args = parser.parse_args()
    output = args.output or Path("data/genki_faces_aligned.npz" if args.align else "data/genki_faces.npz")
    prepare_dataset(args.archive, output, args.align)
