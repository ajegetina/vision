# Pothole Detection Pipeline Architecture

## Overview
This document outlines the architecture of the end-to-end pothole detection and measurement pipeline designed to process dashboard camera footage, identify road defects, and quantify their severity.

## System Workflow

```mermaid
graph TD
    Input[Input Video/Frames] --> Restoration[Restoration Engine]
    Restoration --> IPM[Inverse Perspective Mapping]
    IPM --> Segmentation[Segmentation Engine]
    Segmentation --> Measurement[Area Calculator]
    Measurement --> Reporting[CSV Report & Visualization]

    subgraph "Sprint 2: Restoration"
    Restoration --> Stabilize[Stabilization]
    Restoration --> RollingShutter[Rolling Shutter Correction]
    Restoration --> Deblur[Deblurring]
    Restoration --> Shadow[Shadow Removal (Retinex)]
    end

    subgraph "Sprint 1: IPM"
    IPM --> Undistort[Lens Undistortion]
    IPM --> Warp[Perspective Warp (BEV)]
    end

    subgraph "Sprint 3: Detection"
    Segmentation --> Color[Color Anomaly Lab]
    Segmentation --> Texture[Texture Variance LBP]
    Segmentation --> Edge[Edge Density Canny]
    Color --> Combine[Weighted Fusion]
    Texture --> Combine
    Edge --> Combine
    Combine --> Refine[Morphological Refinement]
    end
```

## Module Description

### 1. Restoration Engine (`restoration_engine.py`)
Responsible for cleaning raw input frames to improve downstream processing accuracy.
*   **Stabilization**: Uses ORB feature matching and affine transformations to align frames and reduce camera shake.
*   **Rolling Shutter Correction**: Detects skewed vertical lines using Hough Transform and shears the image to correct sensor readout distortion.
*   **Deblurring**:
    *   Detects blur using Laplacian variance.
    *   Applies Unsharp Masking for mild blur.
    *   Applies Wiener Deconvolution for severe motion blur.
*   **Shadow Removal**: Implements Multi-Scale Retinex (MSR) to normalize illumination and recover details in shadowed regions without over-amplifying noise.

### 2. Inverse Perspective Mapping (`ipm_calibrated.py` & `camera_calibration.py`)
Transforms the camera's perspective view into a metric-accurate Bird's Eye View (BEV).
*   **Camera Calibration**: Uses checkerboard patterns to compute the camera matrix and distortion coefficients (`camera_calibration.py`).
*   **Undistortion**: Removes radial and tangential lens distortion.
*   **Perspective Transform**: Warps the road surface to a top-down view, ensuring that pixels correspond to uniform real-world units (e.g., 10 pixels = 1 cm).

### 3. Segmentation Engine (`segmentation_engine.py`)
Identifies potholes using a multi-feature fusion approach (Updated Sprint 3).
*   **Color Analysis**: Explicitly targets "Earth" tones (Brown/Orange) using Lab color space and suppresses neutral "Road" colors (Grey). Includes a **Lightness Filter** (`L < 135`) to distinguish dark potholes from bright dirt roads.
*   **Texture Analysis**: Computes Local Binary Patterns (LBP) and calculates local variance. High-variance regions indicate rough pothole texture.
*   **Edge Density Heatmap**: Replaced simple edge detection with a density-based approach. Blurs Canny edges with a large kernel (101x101) to create a "Roughness Map," allowing massive fragmented potholes to be detected as single objects.
*   **Fusion**: weighted voting (Color: 0.4, Texture: 0.2, Edge Density: 0.4).
*   **Filtering**:
    *   **Morphological**: Aggressive closing to merge fragments.
    *   **Geometric**: Filters candidates based on area (Min: 300px, Max: 2,000,000px) and circularity.
    *   **Shadow**: Boosts detection in very dark regions where color information is lost.

### 4. Measurement & Reporting (`pothole_pipeline.py` & `area_calculator.py`)
Quantifies the detected potholes.
*   **Area Calculation**: Uses Green's theorem (contour integration) to calculate the area of detected blobs in pixels.
*   **Metric Conversion**: Converts pixel area to square centimeters using the calibrated scale factor.
*   **Reporting**: Outputs a CSV file containing Frame ID, Pothole ID, Area (cm²), and Centroid coordinates. Generates annotated images for visual verification.

## Data Flow
1.  **Raw Video** -> `RestorationEngine` -> **Restored Image**
2.  **Restored Image** -> `IPM` -> **Top-Down Road View**
3.  **Top-Down View** -> `SegmentationEngine` -> **Pothole Contours**
4.  **Pothole Contours** -> `PotholePipeline` -> **Final CSV Report**
