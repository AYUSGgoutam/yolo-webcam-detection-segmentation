# Live Webcam Detection and Segmentation

Compare two ways to visualize the same object on a live camera feed. A bounding box shows its location. An instance mask outlines the pixels that belong to it. The app uses a pretrained Ultralytics YOLO26 segmentation model and OpenCV to switch between those views while the camera runs.

## Run locally

From the repository root, use a Python environment on a computer with a webcam and a desktop display.

```bash
python -m pip install -r requirements.txt
python main.py
```

The first run downloads `yolo26n-seg.pt` if it is missing. Click the preview window to use the keyboard controls.

| Key | Action |
| --- | --- |
| `1`, `2`, `3` | Show boxes, masks, or both |
| `S` | Save the annotated frame as a JPEG |
| `R` | Start or stop an MP4 recording |
| `Q` or `Esc` | Close the preview |

The overlay shows frame rate, object count, and the most frequent detected classes. Snapshots and recordings are saved in `output/`.

## Camera and model options

For a second camera, run `python main.py --camera 1`. To start in mask view with a higher confidence threshold, run `python main.py --mode segmentation --conf 0.5`. Use `python main.py --help` for the full list.

[View the detection and rendering loop](main.py)
