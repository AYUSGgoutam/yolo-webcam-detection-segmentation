    
"""Live webcam object detection + instance segmentation with Ultralytics YOLO26.

Controls:
  1: Bounding boxes only
  2: Segmentation masks only
  3: Bounding boxes + masks
  R: Start/stop recording
  S: Save screenshot
  Q / Esc: Quit
"""

import argparse
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time YOLO26 webcam object detection and segmentation"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--model", default="yolo26n-seg.pt", help="YOLO instance segmentation model")
    parser.add_argument("--mode", choices=("detection", "segmentation", "both"), default="both")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold, 0 to 1")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO input image size")
    parser.add_argument("--width", type=int, default=640, help="Requested camera width")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height")
    parser.add_argument("--mirror", action="store_true", help="Mirror image like a selfie camera")
    parser.add_argument("--record", action="store_true", help="Begin recording when started")
    parser.add_argument("--video-fps", type=float, default=20, help="Output video frames per second")
    return parser.parse_args()


def open_webcam(index, width, height):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    if not camera.isOpened() and backend != cv2.CAP_ANY:
        camera.release()
        camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Cannot open webcam {index}. Check camera permission, close Zoom/Teams, "
            "or try --camera 1."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return camera


def make_writer(frame, fps):
    height, width = frame.shape[:2]
    filename = OUTPUT_DIR / f"webcam_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(filename), codec, fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("Could not start MP4 recording. Check codec / output permissions.")
    print(f"Recording started: {filename}")
    return writer


def draw_status(frame, result, mode, fps, recording):
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, min(96, height)), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)

    ids = result.boxes.cls.int().cpu().tolist() if result.boxes is not None else []
    counts = Counter(result.names[int(class_id)] for class_id in ids)
    summary = ", ".join(f"{name}: {count}" for name, count in counts.most_common(4))
    if not summary:
        summary = "No objects found"
    summary = summary[:max(20, width // 9)]

    cv2.putText(
        frame, f"MODE: {mode.upper()} | FPS: {fps:.1f} | Objects: {len(ids)}",
        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
    )
    cv2.putText(frame, summary, (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(
        frame, "1:Boxes 2:Masks 3:Both R:Record S:Snapshot Q:Quit",
        (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1,
    )
    if recording:
        cv2.circle(frame, (max(15, width - 17), 20), 8, (0, 0, 255), -1)
    return frame

def main():
    args = parse_args()
    if not 0 <= args.conf <= 1:
        raise ValueError("--conf must be from 0 to 1")
    if args.imgsz <= 0 or args.video_fps <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("Image size, camera dimensions, and video FPS must be positive")

    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Loading segmentation model: {args.model}")
    print("The pretrained model downloads automatically on its first run (internet needed).")
    model = YOLO(args.model)
    if model.task != "segment":
        raise ValueError("Use an instance segmentation model, e.g. yolo26n-seg.pt")

    camera = open_webcam(args.camera, args.width, args.height)
    writer = None
    current_mode = args.mode
    previous_time = time.perf_counter()
    fps = 0.0

    print("Webcam running. Click the preview window to use keyboard shortcuts.")
    print("1=Detection, 2=Segmentation, 3=Both, R=Record, S=Snapshot, Q=Quit")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("No camera frame received. Stopping.")
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            result = model.predict(
                source=frame,
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )[0]

            annotated = result.plot(
                boxes=current_mode in ("detection", "both"),
                masks=current_mode in ("segmentation", "both"),
                labels=True,
                conf=True,
            )

            now = time.perf_counter()
            elapsed = max(now - previous_time, 1e-6)
            instant_fps = 1.0 / elapsed
            fps = instant_fps if fps == 0 else 0.85 * fps + 0.15 * instant_fps
            previous_time = now

            if args.record and writer is None:
                writer = make_writer(annotated, args.video_fps)
                args.record = False

            draw_status(annotated, result, current_mode, fps, writer is not None)
            if writer is not None:
                writer.write(annotated)

            cv2.imshow("YOLO26 | Webcam Detection + Segmentation", annotated)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("1"):
                current_mode = "detection"
            elif key == ord("2"):
                current_mode = "segmentation"
            elif key == ord("3"):
                current_mode = "both"
            elif key == ord("s"):
                image_path = OUTPUT_DIR / f"screenshot_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
                if cv2.imwrite(str(image_path), annotated):
                    print(f"Screenshot saved: {image_path}")
                else:
                    print("Screenshot could not be saved")
            elif key == ord("r"):
                if writer is not None:
                    writer.release()
                    writer = None
                    print("Recording stopped and saved.")
                else:
                    writer = make_writer(annotated, args.video_fps)
    finally:
        camera.release()
        if writer is not None:
            writer.release()
            print("Recording stopped and saved.")
        cv2.destroyAllWindows()
        print("Webcam closed.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)