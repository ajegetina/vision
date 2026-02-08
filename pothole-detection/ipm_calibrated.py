"""
IPM with Camera Calibration Integration
========================================

This script demonstrates how to use camera calibration
with your IPM (Inverse Perspective Mapping) pipeline.

Workflow:
1. Load calibration parameters (from camera_calibration.py)
2. Undistort each video frame
3. Apply IPM transformation
4. Display/save results

Usage:
------
Run camera_calibration.py first to create calibration data,
then use this script for calibrated IPM processing.
"""

import cv2
import numpy as np
import os

# Import calibration utilities
from camera_calibration import load_calibration, undistort_image, CALIBRATION_DIR


# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_VIDEO = 'dashboard-recording.mp4'
OUTPUT_VIDEO = 'dashboard-IPM-calibrated.mp4'
FRAME_WIDTH, FRAME_HEIGHT = 1280, 800

# Scale factor to achieve 10 pixels = 1 cm (from scale_calibration.py)
SCALE_FACTOR = 1.5761
PIXELS_PER_CM = 10.0  # Target: 10 pixels per centimeter


# ============================================================================
# IPM FUNCTION (with calibration support)
# ============================================================================

def IPM(image, camera_matrix=None, dist_coeffs=None):
    """
    Apply Inverse Perspective Mapping to create a bird's eye view.
    
    Args:
        image: Input image
        camera_matrix: Optional camera matrix for undistortion
        dist_coeffs: Optional distortion coefficients
    
    Returns:
        Bird's eye view image
    """
    # Step 1: Undistort if calibration provided
    if camera_matrix is not None and dist_coeffs is not None:
        image = undistort_image(image, camera_matrix, dist_coeffs, crop=False)
        # Resize back to expected dimensions if needed
        image = cv2.resize(image, (image.shape[1], image.shape[0]))
    
    # Dimensions of the image
    height, width = image.shape[:2]

    # IPM Parameters - tuned for your camera setup
    src_margin = 0     # Pixels to inset from sides at the top
    roi_top = 90       # Start ROI at height/2 + roi_top
    bottom_crop = 260  # Pixels to crop from the bottom (exclude dashboard)
    
    # Calculate the effective bottom (excluding dashboard)
    effective_bottom = height - bottom_crop
    
    # Source points (trapezoid in camera view - road region ONLY)
    # Top of trapezoid is narrower (distant road), bottom is wider (close road)
    original_points = np.float32([
        [src_margin, (height // 2) + roi_top],         # Top-left (narrower at top)
        [width - src_margin, (height // 2) + roi_top], # Top-right (narrower at top)
        [width - 50, effective_bottom],                 # Bottom-right (exclude sides too)
        [50, effective_bottom],                         # Bottom-left (exclude sides too)
    ])

    # Destination points (FULL WIDTH rectangle in BEV)
    destination_points = np.float32([
        [0, 0],                    # Top-left corner
        [width, 0],                # Top-right corner  
        [width, height],           # Bottom-right corner
        [0, height],               # Bottom-left corner
    ])

    # Compute perspective transform matrix
    matrix = cv2.getPerspectiveTransform(original_points, destination_points)
    
    # Apply the transformation - output is full width rectangle
    warped_image = cv2.warpPerspective(image, matrix, (width, height))

    return warped_image


def IPM_metric(image, camera_matrix=None, dist_coeffs=None):
    """
    Apply IPM and scale output to achieve 10 pixels = 1 cm.
    
    This is the metric-accurate version for area measurements.
    Use this for Sprint 1 deliverable.
    """
    # Get standard IPM output
    ipm_output = IPM(image, camera_matrix, dist_coeffs)
    
    # Apply scale factor to achieve 10 px/cm
    h, w = ipm_output.shape[:2]
    new_w = int(w * SCALE_FACTOR)
    new_h = int(h * SCALE_FACTOR)
    
    metric_output = cv2.resize(ipm_output, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    return metric_output


def picture_in_picture(main_image, overlay_image, img_ratio=3, border_size=3, x_margin=30, y_offset_adjust=-100):
    """
    Overlay an image onto a main image with a white border.
    """
    if main_image is None or overlay_image is None:
        raise ValueError("One or both images are None.")

    # Resize the overlay image
    new_height = main_image.shape[0] // img_ratio
    new_width = int(new_height * (overlay_image.shape[1] / overlay_image.shape[0]))
    overlay_resized = cv2.resize(overlay_image, (new_width, new_height))

    # Add a white border
    overlay_with_border = cv2.copyMakeBorder(
        overlay_resized,
        border_size, border_size, border_size, border_size,
        cv2.BORDER_CONSTANT, value=[255, 255, 255]
    )

    # Determine overlay position
    x_offset = main_image.shape[1] - overlay_with_border.shape[1] - x_margin
    y_offset = (main_image.shape[0] // 2) - overlay_with_border.shape[0] + y_offset_adjust

    # Ensure we don't go out of bounds
    y_offset = max(0, y_offset)
    x_offset = max(0, x_offset)

    # Overlay the image
    main_image[y_offset:y_offset + overlay_with_border.shape[0], 
               x_offset:x_offset + overlay_with_border.shape[1]] = overlay_with_border

    return main_image


def process_video_with_calibration(use_calibration=True):
    """
    Process video with optional camera calibration.
    """
    print("="*60)
    print("IPM Video Processing" + (" with Calibration" if use_calibration else ""))
    print("="*60)
    
    # Load calibration if available and requested
    camera_matrix = None
    dist_coeffs = None
    
    if use_calibration:
        try:
            camera_matrix, dist_coeffs, _ = load_calibration()
            print("✓ Loaded camera calibration")
        except Exception as e:
            print(f"⚠ No calibration found: {e}")
            print("  Running without undistortion...")
    
    # Open video
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Error: Unable to open video: {INPUT_VIDEO}")
        return

    # Create output directory for frames
    import os
    output_dir = "ipm_frames"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving frames to: {output_dir}/")

    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing {total_frames} frames...")
    print("Press 'q' to stop")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # Apply IPM (with optional calibration) - top-down bird's eye view
        frame_ipm = IPM(frame.copy(), camera_matrix, dist_coeffs)

        # Save frame as image (no text overlay for clean output)
        frame_path = os.path.join(output_dir, f"frame_{frame_count:05d}.jpg")
        cv2.imwrite(frame_path, frame_ipm)

        # Display with frame info (for preview only)
        display = frame_ipm.copy()
        cv2.putText(display, f"Frame: {frame_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('IPM Processing', display)

        frame_count += 1
        
        if frame_count % 100 == 0:
            print(f"  Saved {frame_count}/{total_frames} frames...")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Processing stopped by user")
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n✓ Saved {frame_count} frames to: {output_dir}/")


def compare_calibrated_vs_uncalibrated(test_image_path=None):
    """
    Show side-by-side comparison of IPM with and without calibration.
    """
    print("="*60)
    print("Comparison: Calibrated vs Uncalibrated IPM")
    print("="*60)
    
    # Load test image (use first frame if no image specified)
    if test_image_path is None:
        cap = cv2.VideoCapture(INPUT_VIDEO)
        ret, image = cap.read()
        cap.release()
        if not ret:
            print("Error: Could not read video frame")
            return
    else:
        image = cv2.imread(test_image_path)
        if image is None:
            print(f"Error: Could not read image: {test_image_path}")
            return
    
    image = cv2.resize(image, (FRAME_WIDTH, FRAME_HEIGHT))
    
    # Load calibration
    try:
        camera_matrix, dist_coeffs, _ = load_calibration()
        print("✓ Loaded calibration")
    except Exception as e:
        print(f"No calibration found: {e}")
        print("Run camera_calibration.py first!")
        return
    
    # IPM without calibration
    ipm_uncalibrated = IPM(image.copy())
    
    # IPM with calibration
    ipm_calibrated = IPM(image.copy(), camera_matrix, dist_coeffs)
    
    # Create comparison
    # Top row: original and undistorted
    undistorted = undistort_image(image.copy(), camera_matrix, dist_coeffs, crop=False)
    undistorted = cv2.resize(undistorted, (FRAME_WIDTH, FRAME_HEIGHT))
    
    # Add labels
    cv2.putText(image, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(undistorted, "Undistorted", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(ipm_uncalibrated, "IPM (no calib)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(ipm_calibrated, "IPM (calibrated)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Stack images (2x2 grid)
    top_row = np.hstack([image, undistorted])
    bottom_row = np.hstack([ipm_uncalibrated, ipm_calibrated])
    comparison = np.vstack([top_row, bottom_row])
    
    # Resize for display
    scale = min(1.0, 1400 / comparison.shape[1])
    comparison_display = cv2.resize(comparison, None, fx=scale, fy=scale)
    
    cv2.imshow("Calibration Comparison", comparison_display)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save comparison
    output_path = "ipm_calibration_comparison.png"
    cv2.imwrite(output_path, comparison)
    print(f"Saved comparison to: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("IPM WITH CALIBRATION")
    print("="*60)
    print("\nOptions:")
    print("  1. Process video with calibration")
    print("  2. Process video without calibration")  
    print("  3. Compare calibrated vs uncalibrated")
    print("  q. Quit")
    
    choice = input("\nEnter choice: ").strip().lower()
    
    if choice == '1':
        process_video_with_calibration(use_calibration=True)
    elif choice == '2':
        process_video_with_calibration(use_calibration=False)
    elif choice == '3':
        compare_calibrated_vs_uncalibrated()
    elif choice == 'q':
        print("Goodbye!")
    else:
        print("Invalid choice")
