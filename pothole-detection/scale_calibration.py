"""
Scale Calibration Script for IPM
================================

This script helps calibrate the IPM output to achieve 10 pixels = 1 cm.

Usage:
1. Run this script with a checkerboard image on the ground
2. Click on the left and right edges of the checkerboard in the IPM view
3. The script calculates the required scale factor

Your checkerboard: 9x6 inner corners, 25mm squares = 10 squares wide = 25cm total width
"""

import cv2
import numpy as np
import sys
from camera_calibration import load_calibration, undistort_image

# ============================================================================
# CONFIGURATION
# ============================================================================

# Known checkerboard dimensions (9 inner corners = 10 squares, each 25mm)
CHECKERBOARD_WIDTH_CM = 25.0  # 10 squares × 2.5cm each

# Target scale: 10 pixels per cm
TARGET_PIXELS_PER_CM = 10.0

# IPM Parameters (must match ipm_calibrated.py)
FRAME_WIDTH, FRAME_HEIGHT = 1280, 800


# ============================================================================
# IPM FUNCTION (copied from ipm_calibrated.py)
# ============================================================================

def IPM(image, camera_matrix=None, dist_coeffs=None):
    """Apply IPM transformation - must match ipm_calibrated.py."""
    if camera_matrix is not None and dist_coeffs is not None:
        image = undistort_image(image, camera_matrix, dist_coeffs, crop=False)
        image = cv2.resize(image, (image.shape[1], image.shape[0]))
    
    height, width = image.shape[:2]
    
    # IPM Parameters (must match ipm_calibrated.py)
    src_margin = 0     # Pixels to inset from sides at the top
    roi_top = 90       # Start ROI at height/2 + roi_top
    bottom_crop = 260  # Pixels to crop from bottom
    
    # Calculate effective bottom
    effective_bottom = height - bottom_crop
    
    # Source points (trapezoid in camera view - road region)
    original_points = np.float32([
        [src_margin, (height // 2) + roi_top],
        [width - src_margin, (height // 2) + roi_top],
        [width - 50, effective_bottom],
        [50, effective_bottom],
    ])

    # Destination points - FULL WIDTH rectangle
    destination_points = np.float32([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height],
    ])

    matrix = cv2.getPerspectiveTransform(original_points, destination_points)
    warped_image = cv2.warpPerspective(image, matrix, (width, height))

    return warped_image


# ============================================================================
# CLICK MEASUREMENT
# ============================================================================

click_points = []

def mouse_callback(event, x, y, flags, param):
    global click_points
    if event == cv2.EVENT_LBUTTONDOWN:
        click_points.append((x, y))
        print(f"  Point {len(click_points)}: ({x}, {y})")


def measure_scale(image_path):
    """Measure the current pixel scale and calculate required adjustment."""
    global click_points
    click_points = []
    
    print("\n" + "="*60)
    print("SCALE CALIBRATION")
    print("="*60)
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image: {image_path}")
        return
    
    image = cv2.resize(image, (FRAME_WIDTH, FRAME_HEIGHT))
    
    # Skip calibration (current calibration has issues)
    camera_matrix, dist_coeffs = None, None
    print("ℹ Proceeding without undistortion")
    
    # Apply IPM
    ipm_image = IPM(image.copy(), camera_matrix, dist_coeffs)
    
    # Show the IPM image and wait for clicks
    print("\n" + "-"*40)
    print("INSTRUCTIONS:")
    print("  1. Click on the LEFT edge of the checkerboard")
    print("  2. Click on the RIGHT edge of the checkerboard")
    print("  3. Press 'r' to reset points")
    print("  4. Press 'q' when done")
    print("-"*40 + "\n")
    
    cv2.namedWindow("IPM - Click to Measure")
    cv2.setMouseCallback("IPM - Click to Measure", mouse_callback)
    
    while True:
        display = ipm_image.copy()
        
        # Draw clicked points
        for i, pt in enumerate(click_points):
            cv2.circle(display, pt, 5, (0, 255, 0), -1)
            cv2.putText(display, str(i+1), (pt[0]+10, pt[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw line between points if we have 2
        if len(click_points) >= 2:
            cv2.line(display, click_points[0], click_points[1], (0, 255, 255), 2)
            
            # Calculate distance
            dx = click_points[1][0] - click_points[0][0]
            dy = click_points[1][1] - click_points[0][1]
            pixel_distance = np.sqrt(dx*dx + dy*dy)
            
            # Calculate current scale
            current_pixels_per_cm = pixel_distance / CHECKERBOARD_WIDTH_CM
            
            # Calculate required scale factor
            scale_factor = TARGET_PIXELS_PER_CM / current_pixels_per_cm
            
            # Display info
            info_text = [
                f"Measured: {pixel_distance:.1f} pixels",
                f"Known width: {CHECKERBOARD_WIDTH_CM} cm",
                f"Current: {current_pixels_per_cm:.2f} px/cm",
                f"Target: {TARGET_PIXELS_PER_CM} px/cm",
                f"Scale factor: {scale_factor:.4f}",
            ]
            
            for i, text in enumerate(info_text):
                cv2.putText(display, text, (10, 30 + i*25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.putText(display, "Click left/right edges of checkerboard | 'r'=reset | 'q'=quit", 
                   (10, FRAME_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow("IPM - Click to Measure", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            click_points = []
            print("  Points reset")
    
    cv2.destroyAllWindows()
    
    # Print final results
    if len(click_points) >= 2:
        dx = click_points[1][0] - click_points[0][0]
        dy = click_points[1][1] - click_points[0][1]
        pixel_distance = np.sqrt(dx*dx + dy*dy)
        current_pixels_per_cm = pixel_distance / CHECKERBOARD_WIDTH_CM
        scale_factor = TARGET_PIXELS_PER_CM / current_pixels_per_cm
        
        print("\n" + "="*60)
        print("CALIBRATION RESULTS")
        print("="*60)
        print(f"  Checkerboard width: {CHECKERBOARD_WIDTH_CM} cm")
        print(f"  Measured pixels: {pixel_distance:.1f}")
        print(f"  Current scale: {current_pixels_per_cm:.2f} pixels/cm")
        print(f"  Target scale: {TARGET_PIXELS_PER_CM} pixels/cm")
        print(f"\n  >>> SCALE_FACTOR = {scale_factor:.4f}")
        print(f"\n  To achieve 10 px/cm, multiply IPM output dimensions by {scale_factor:.4f}")
        print("="*60)
        
        return scale_factor
    else:
        print("Not enough points selected")
        return None


if __name__ == "__main__":
    # Default to the provided image
    image_path = "calibration_data/images_converted/IMG_3124.jpg"
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    
    scale_factor = measure_scale(image_path)
