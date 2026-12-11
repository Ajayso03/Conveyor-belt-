# Conveyor Belt Parcel Monitoring System — V13 Final

## Project overview

This project uses classical computer vision with OpenCV to detect and track moving parcels on a conveyor belt, record parcels that cross a configured counting line, and estimate horizontal belt motion using optical flow.

The implementation is a single-file Python application. It processes a video, writes an annotated MP4, and exports CSV logs for crossing events, tracking observations, and belt-speed estimates.

## Features

- Conveyor-region (ROI) masking.
- Motion-based parcel detection using a MOG2 foreground model.
- Bounding-box geometry checks and overlapping-contour suppression.
- Centroid-based, motion-predictive tracking with persistent track IDs.
- Right-to-left crossing confirmation and one-count-per-track handling.
- Short-window duplicate crossing suppression.
- Sparse Lucas–Kanade optical flow with forward/backward validation.
- Rolling-median and exponential smoothing for belt-speed estimates.
- Annotated video and CSV diagnostic outputs.

## Requirements

- Python 3.9 or newer recommended.
- OpenCV (`opencv-python`)
- NumPy

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

Place the source video in the project folder. The example below assumes it is named `Conveyor.MP4.mp4`.

```bash
python -u main_v13_final_restored.py --source "Conveyor.MP4.mp4" --min-area 7000 --output "output/demo_annotated_v13_final_restored.mp4" --audit "output/crossing_audit_v13_final_restored.csv" --observations "output/observations_v13_final_restored.csv" --speed-log "output/speed_v13_final_restored.csv"
```

If the video has a different filename or location, replace the value after `--source` with its path.

## Outputs

| Output | Description |
|---|---|
| `demo_annotated_v13_final_restored.mp4` | Annotated video with parcel IDs, count, counting line, ROI and belt-speed overlay. |
| `crossing_audit_v13_final_restored.csv` | One row per crossing candidate, including the decision and running count. |
| `observations_v13_final_restored.csv` | Per-frame detection and tracking observations. |
| `speed_v13_final_restored.csv` | Per-frame belt-speed estimate, estimator source, feature count and hold age. |

The application creates output directories when needed.

## How the system works

1. The video is read frame by frame.
2. A polygonal ROI restricts processing to the conveyor area.
3. MOG2 foreground segmentation identifies moving regions.
4. Contours are filtered by area, dimensions, aspect ratio and ROI membership.
5. Detections are associated with existing tracks using predicted position, distance and bounding-box overlap.
6. A track is counted when its observed trajectory confirms a right-to-left crossing of the configured line.
7. Optical flow is measured in an exposed belt region, with active parcel boxes excluded where possible.
8. The annotated frame and per-frame speed data are written to output files.

## Important interpretation and limitations

- The default speed unit is **pixels per second (px/s)**. This is image-plane motion, not a calibrated physical conveyor speed.
- Converting px/s to m/s requires a reliable physical scale measured in the same image region and accounting for perspective. The previously discussed parcel dimensions of approximately 40 cm × 30 cm were visual estimates, not verified measurements; therefore, the provisional 0.23 m/s figure must not be presented as a confirmed measurement.
- Motion-based foreground detection can miss parcels, fragment tracks, or merge nearby objects under difficult lighting, overlap, shadows or camera conditions.
- The run's four accepted crossing events and repeatability across two identical runs are software observations, not independent proof that the video contains exactly four real parcel crossings.
- For a formal accuracy claim, manually annotate every genuine crossing in the source footage and compare the system's event log against that ground truth.
- The system is a classical OpenCV baseline; it does not use a trained object-detection model.

## Suggested submission contents

Keep:
- This README.
- `main_v13_final_restored.py`.
- `requirements.txt`.
- The final annotated output video.
- The final crossing audit and speed log.
- The source video only if the submission instructions permit it and its size is acceptable.

Keep older V12/V13 experimental scripts, release-candidate files and duplicate test videos in a separate archive, not in the main submission folder.
