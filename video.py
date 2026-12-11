import argparse
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from smile import CLASS_NAMES, crop_face, detect_faces, face_tensor, make_face_detector
from face_alignment import FaceAligner
from model_variants import MODEL_NAMES, load_variant, variant_weights


@torch.inference_mode()
def annotate_frame(frame, detector, model, device, aligner=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detect_faces(gray, detector)
    if not boxes:
        cv2.putText(frame, "No face detected", (12, 29), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, (30, 190, 255), 2, cv2.LINE_AA)
        return []

    if aligner is None:
        faces = np.stack([crop_face(gray, box) for box in boxes])
    else:
        faces = np.stack([aligner.align(gray, box)[0] for box in boxes])
    logits = model(face_tensor(faces).to(device))
    scores, classes = logits.softmax(dim=1).max(dim=1)
    predictions = classes.cpu().tolist()
    for (x, y, width, height), label, score in zip(boxes, predictions, scores.cpu().tolist()):
        color = (20, 160, 30) if label == 1 else (30, 90, 210)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        draw_label(frame, x, y, f"{CLASS_NAMES[label]} {score:.0%}", color)
    return predictions


def draw_label(frame, x, y, text, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(frame.shape[:2]) / 930)
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x = max(0, min(x, frame.shape[1] - width - 8))
    top = max(0, y - height - baseline - 8)
    cv2.rectangle(frame, (x, top), (x + width + 8, top + height + baseline + 8), color, -1)
    cv2.putText(frame, text, (x + 4, top + height + 4), font, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def run_video(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = getattr(args, "model", "baseline")
    weights = args.weights or variant_weights(name)
    model = load_variant(name, weights, device)
    aligner = FaceAligner() if name == "aligned" else None
    detector = make_face_detector()
    source = str(args.input) if args.input else args.camera
    capture = cv2.VideoCapture(source)
    writer = None
    frame_count, no_face_frames = 0, 0
    class_counts = [0, 0]
    window = "Smile detection | Space: pause | Q: quit"
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0

        while True:
            start = perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            predictions = annotate_frame(frame, detector, model, device, aligner)
            frame_count += 1
            no_face_frames += not predictions
            for label in predictions:
                class_counts[label] += 1

            if args.output:
                if writer is None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f"Cannot write output video: {args.output}")
                writer.write(frame)

            if not args.no_display:
                scale = min(1.0, 850 / max(frame.shape[:2]))
                preview = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
                cv2.imshow(window, preview)
                remaining = 1 / fps - (perf_counter() - start)
                key = cv2.waitKey(max(1, round(1000 * remaining)) if args.input else 1) & 0xFF
                if key == ord(" "):
                    key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
        if frame_count == 0:
            raise RuntimeError(f"No frames could be read from: {source}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"Frames: {frame_count} | Frames without a face: {no_face_frames}")
    print(f"Face predictions: No smile={class_counts[0]} | Smile={class_counts[1]}")
    if args.output:
        print(f"Annotated video: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect smiles on every face in a video or webcam frame.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Path to an input video")
    source.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--model", choices=MODEL_NAMES, default="baseline")
    parser.add_argument("--output", type=Path, help="Save annotated frames to an MP4 (without audio)")
    parser.add_argument("--no-display", action="store_true", help="Process an input file without a preview window")
    args = parser.parse_args()
    if args.no_display and not (args.input and args.output):
        parser.error("--no-display requires both --input and --output.")
    if args.output and args.output.suffix.lower() != ".mp4":
        parser.error("The output path must end in .mp4.")
    if args.input and args.output and args.input.resolve() == args.output.resolve():
        parser.error("The input and output paths must differ.")
    try:
        run_video(args)
    except (OSError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")
