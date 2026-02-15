# Pothole Detection Pipeline (Sprint 3)

This project implements a computer vision pipeline for detecting potholes in road images using a multi-feature segmentation approach.

## Key Features
- **Restoration**: Shadow removal and deblurring (Sprint 2).
- **Segmentation**: Combines Color (Earth tones), Texture (LBP), and Edge Density to identify potholes.
- **Robustness**: Handles massive full-frame potholes and small initial cracks.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Run Final Pipeline (CSV Report Generation)
Process all restored frames and generate a CSV report (Sprint 3 Deliverable):

```bash
python pothole_pipeline.py --input pothole-frames-restored/ --output report.csv
```

Or run on a video file:
```bash
python pothole_pipeline.py --video road_video.mp4 --output report.csv
```

### Run Segmentation Engine (Debug Mode)
Process images individually for tuning segmentation parameters:

```bash
python segmentation_engine.py --debug
```

### Pipeline Options
*   `--input`: Input directory or video file.
*   `--output`: Output CSV report path.
*   `--scale`: Pixels per cm (default: 10).
*   `--min-area`: Minimum area in cm² (default: 5).
*   `--max-area`: Maximum area in cm² (default: 5000).

## Architecture
See [architecture.md](architecture.md) for detailed pipeline design.
