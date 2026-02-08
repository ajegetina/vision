"""
Camera Calibration Script using Checkerboard Pattern
=====================================================

This script performs camera calibration using a checkerboard pattern.
It can:
1. Capture calibration images from a camera or video
2. Load existing calibration images from a folder
3. Detect checkerboard corners
4. Compute camera matrix and distortion coefficients
5. Save calibration parameters for later use
6. Demonstrate undistortion on test images

Usage:
------
1. Print a checkerboard pattern (or use one on a screen)
2. Run this script and follow the prompts
3. Use the saved calibration in your IPM pipeline

Author: Camera Calibration for IPM-Mapping Project
"""

import cv2
import numpy as np
import glob
import os
import json
from datetime import datetime
from PIL import Image

# Register HEIF/HEIC support (for iPhone photos)
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False
    print("Warning: pillow-heif not installed. HEIF/HEIC images won't be supported.")
    print("Install with: pip install pillow-heif")


# ============================================================================
# CONFIGURATION - Adjust these to match your checkerboard
# ============================================================================

# Number of INNER corners (not squares!) in the checkerboard
# For a standard 10x7 checkerboard, use (9, 6)
CHECKERBOARD_SIZE = (9, 6)

# Size of each square in mm (or any unit - affects real-world measurements)
SQUARE_SIZE = 25.0  # mm

# Directory to save calibration images and results
CALIBRATION_DIR = "calibration_data"

# Minimum number of valid images needed for calibration
MIN_IMAGES = 10


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_calibration_dir():
    """Create directory structure for calibration data."""
    dirs = [
        CALIBRATION_DIR,
        os.path.join(CALIBRATION_DIR, "images"),
        os.path.join(CALIBRATION_DIR, "results")
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs


def read_image(image_path):
    """
    Read an image file, with support for HEIF/HEIC format (iPhone photos).
    
    Falls back to PIL if cv2.imread fails (common for HEIF files with .jpeg extension).
    
    Args:
        image_path: Path to the image file
        
    Returns:
        numpy.ndarray: Image in BGR format (OpenCV compatible), or None if failed
    """
    # First try with OpenCV (fastest for standard formats)
    img = cv2.imread(image_path)
    if img is not None:
        return img
    
    # Fallback to PIL (supports HEIF via pillow-heif)
    try:
        pil_image = Image.open(image_path)
        # Convert to RGB if needed (HEIF may be in different modes)
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        # Convert PIL to OpenCV format (RGB -> BGR)
        img = np.array(pil_image)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
    except Exception as e:
        print(f"    Error reading {image_path}: {e}")
        return None


def generate_object_points():
    """
    Generate 3D points for the checkerboard corners in the world coordinate system.
    The checkerboard is assumed to be on the Z=0 plane.
    """
    objp = np.zeros((CHECKERBOARD_SIZE[0] * CHECKERBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD_SIZE[0], 0:CHECKERBOARD_SIZE[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE  # Scale by square size
    return objp


def find_checkerboard_corners(image, show_result=True):
    """
    Find checkerboard corners in an image.
    
    Returns:
        tuple: (success, corners, display_image)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Find the checkerboard corners
    # Flags for better corner detection
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD_SIZE, flags)
    
    display_image = image.copy()
    
    if ret:
        # Refine corner positions to sub-pixel accuracy
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        
        if show_result:
            # Draw the corners on the image
            cv2.drawChessboardCorners(display_image, CHECKERBOARD_SIZE, corners, ret)
    
    return ret, corners, display_image


def capture_calibration_images_from_camera(camera_id=0):
    """
    Capture calibration images from a live camera feed.
    
    Instructions:
    - Press SPACE to capture an image when corners are detected
    - Press 'q' to finish capturing
    - Move the checkerboard to different positions and angles
    """
    print("\n" + "="*60)
    print("CAPTURE MODE - Live Camera")
    print("="*60)
    print(f"Looking for {CHECKERBOARD_SIZE[0]}x{CHECKERBOARD_SIZE[1]} inner corners")
    print("\nControls:")
    print("  SPACE - Capture image (when corners detected)")
    print("  Q     - Finish capturing")
    print("\nTips for good calibration:")
    print("  • Capture at least 15-20 images")
    print("  • Move checkerboard to all corners of the frame")
    print("  • Tilt the board at various angles")
    print("  • Keep the board fully visible")
    print("="*60 + "\n")
    
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return []
    
    dirs = create_calibration_dir()
    images_dir = dirs[1]
    
    captured_images = []
    image_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Try to find checkerboard
        found, corners, display = find_checkerboard_corners(frame)
        
        # Add status text
        status = "Corners FOUND - Press SPACE to capture" if found else "No corners detected"
        color = (0, 255, 0) if found else (0, 0, 255)
        cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display, f"Captured: {image_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow("Calibration Capture", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' ') and found:
            # Save the image
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = os.path.join(images_dir, f"calib_{timestamp}.png")
            cv2.imwrite(filename, frame)
            captured_images.append(filename)
            image_count += 1
            print(f"  Captured image {image_count}: {filename}")
            
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nCaptured {len(captured_images)} images")
    return captured_images


def capture_calibration_images_from_video(video_path, frame_interval=30):
    """
    Extract calibration frames from a video file.
    
    Args:
        video_path: Path to the video file
        frame_interval: Extract a frame every N frames
    """
    print("\n" + "="*60)
    print("CAPTURE MODE - Video File")
    print("="*60)
    print(f"Extracting frames from: {video_path}")
    print(f"Frame interval: every {frame_interval} frames")
    print("="*60 + "\n")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video")
        return []
    
    dirs = create_calibration_dir()
    images_dir = dirs[1]
    
    captured_images = []
    frame_count = 0
    saved_count = 0
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            # Try to find checkerboard
            found, corners, display = find_checkerboard_corners(frame, show_result=False)
            
            if found:
                filename = os.path.join(images_dir, f"calib_frame_{frame_count:06d}.png")
                cv2.imwrite(filename, frame)
                captured_images.append(filename)
                saved_count += 1
                print(f"  Frame {frame_count}/{total_frames}: Corners found, saved ({saved_count} total)")
            else:
                print(f"  Frame {frame_count}/{total_frames}: No corners found")
        
        frame_count += 1
    
    cap.release()
    
    print(f"\nExtracted {len(captured_images)} valid frames from video")
    return captured_images


def load_calibration_images(images_dir=None):
    """Load existing calibration images from a directory."""
    if images_dir is None:
        images_dir = os.path.join(CALIBRATION_DIR, "images")
    
    # Support multiple image formats
    patterns = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.heif", "*.heic"]
    images = []
    
    for pattern in patterns:
        images.extend(glob.glob(os.path.join(images_dir, pattern)))
    
    print(f"Found {len(images)} calibration images in {images_dir}")
    return sorted(images)


def perform_calibration(image_paths):
    """
    Perform camera calibration using the provided images.
    
    Returns:
        dict: Calibration results including camera matrix, distortion coefficients, etc.
    """
    print("\n" + "="*60)
    print("PERFORMING CALIBRATION")
    print("="*60)
    
    if len(image_paths) < MIN_IMAGES:
        print(f"Warning: Only {len(image_paths)} images. Recommend at least {MIN_IMAGES}.")
    
    # Prepare object points (same for all images)
    objp = generate_object_points()
    
    # Arrays to store object points and image points
    object_points = []  # 3D points in real world space
    image_points = []   # 2D points in image plane
    
    image_size = None
    valid_images = []
    
    print(f"\nProcessing {len(image_paths)} images...")
    
    for i, img_path in enumerate(image_paths):
        img = read_image(img_path)
        if img is None:
            print(f"  [{i+1}] Could not read: {img_path}")
            continue
        
        if image_size is None:
            image_size = (img.shape[1], img.shape[0])
        
        # Find corners
        ret, corners, _ = find_checkerboard_corners(img, show_result=False)
        
        if ret:
            object_points.append(objp)
            image_points.append(corners)
            valid_images.append(img_path)
            print(f"  [{i+1}] ✓ Corners found: {os.path.basename(img_path)}")
        else:
            print(f"  [{i+1}] ✗ No corners: {os.path.basename(img_path)}")
    
    if len(object_points) < 3:
        print("\nError: Need at least 3 valid images for calibration")
        return None
    
    print(f"\nCalibrating with {len(object_points)} valid images...")
    
    # Perform calibration
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points, 
        image_points, 
        image_size, 
        None, 
        None
    )
    
    # Calculate reprojection error
    total_error = 0
    for i in range(len(object_points)):
        img_points_reproj, _ = cv2.projectPoints(
            object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        error = cv2.norm(image_points[i], img_points_reproj, cv2.NORM_L2) / len(img_points_reproj)
        total_error += error
    
    mean_error = total_error / len(object_points)
    
    print("\n" + "-"*40)
    print("CALIBRATION RESULTS")
    print("-"*40)
    print(f"RMS Reprojection Error: {ret:.4f} pixels")
    print(f"Mean Reprojection Error: {mean_error:.4f} pixels")
    print(f"(Lower is better, <0.5 is excellent, <1.0 is good)")
    
    print(f"\nCamera Matrix:\n{camera_matrix}")
    print(f"\nDistortion Coefficients:\n{dist_coeffs.ravel()}")
    
    # Extract meaningful parameters
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    
    print(f"\nIntrinsic Parameters:")
    print(f"  Focal Length: fx={fx:.2f}, fy={fy:.2f} pixels")
    print(f"  Principal Point: cx={cx:.2f}, cy={cy:.2f} pixels")
    print(f"  Image Size: {image_size[0]}x{image_size[1]}")
    
    # Prepare results dictionary
    results = {
        "calibration_date": datetime.now().isoformat(),
        "checkerboard_size": CHECKERBOARD_SIZE,
        "square_size_mm": SQUARE_SIZE,
        "image_size": image_size,
        "num_images_used": len(object_points),
        "rms_error": float(ret),
        "mean_error": float(mean_error),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.ravel().tolist(),
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy)
    }
    
    return results


def save_calibration(results, filename=None):
    """Save calibration results to files."""
    if results is None:
        print("No results to save")
        return
    
    create_calibration_dir()
    results_dir = os.path.join(CALIBRATION_DIR, "results")
    
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"calibration_{timestamp}"
    
    # Save as JSON (human readable)
    json_path = os.path.join(results_dir, f"{filename}.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved JSON: {json_path}")
    
    # Save as NumPy files (for easy loading in Python)
    np.savez(
        os.path.join(results_dir, f"{filename}.npz"),
        camera_matrix=np.array(results["camera_matrix"]),
        dist_coeffs=np.array(results["dist_coeffs"]),
        image_size=np.array(results["image_size"])
    )
    print(f"Saved NPZ: {os.path.join(results_dir, filename + '.npz')}")
    
    # Also save as the "latest" calibration
    latest_json = os.path.join(results_dir, "calibration_latest.json")
    with open(latest_json, 'w') as f:
        json.dump(results, f, indent=2)
    
    np.savez(
        os.path.join(results_dir, "calibration_latest.npz"),
        camera_matrix=np.array(results["camera_matrix"]),
        dist_coeffs=np.array(results["dist_coeffs"]),
        image_size=np.array(results["image_size"])
    )
    print(f"Saved as latest calibration")


def load_calibration(calibration_path=None):
    """
    Load calibration from file.
    
    Args:
        calibration_path: Path to .npz or .json file. If None, loads latest.
    
    Returns:
        tuple: (camera_matrix, dist_coeffs, image_size)
    """
    if calibration_path is None:
        calibration_path = os.path.join(CALIBRATION_DIR, "results", "calibration_latest.npz")
    
    if calibration_path.endswith('.npz'):
        data = np.load(calibration_path)
        return data['camera_matrix'], data['dist_coeffs'], tuple(data['image_size'])
    
    elif calibration_path.endswith('.json'):
        with open(calibration_path, 'r') as f:
            data = json.load(f)
        return (
            np.array(data['camera_matrix']),
            np.array(data['dist_coeffs']),
            tuple(data['image_size'])
        )
    
    else:
        raise ValueError("Unsupported file format. Use .npz or .json")


def undistort_image(image, camera_matrix, dist_coeffs, crop=True):
    """
    Undistort an image using calibration parameters.
    
    Args:
        image: Input image
        camera_matrix: Camera matrix from calibration
        dist_coeffs: Distortion coefficients from calibration
        crop: If True, crop to valid region; if False, keep all pixels
    
    Returns:
        Undistorted image
    """
    h, w = image.shape[:2]
    
    # Get optimal new camera matrix
    alpha = 0 if crop else 1  # 0 = crop to valid, 1 = keep all
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), alpha, (w, h)
    )
    
    # Undistort
    undistorted = cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)
    
    # Crop if requested
    if crop and roi != (0, 0, 0, 0):
        x, y, w, h = roi
        undistorted = undistorted[y:y+h, x:x+w]
    
    return undistorted


def demo_undistortion(image_path, calibration_path=None):
    """Demonstrate undistortion on a test image."""
    print("\n" + "="*60)
    print("UNDISTORTION DEMO")
    print("="*60)
    
    # Load calibration
    try:
        camera_matrix, dist_coeffs, _ = load_calibration(calibration_path)
        print("Loaded calibration successfully")
    except Exception as e:
        print(f"Error loading calibration: {e}")
        return
    
    # Load test image
    image = read_image(image_path)
    if image is None:
        print(f"Error: Could not read image: {image_path}")
        return
    
    # Undistort
    undistorted = undistort_image(image, camera_matrix, dist_coeffs, crop=False)
    
    # Display side by side
    # Resize if needed for display
    max_width = 800
    scale = min(1.0, max_width / image.shape[1])
    
    original_display = cv2.resize(image, None, fx=scale, fy=scale)
    undistorted_display = cv2.resize(undistorted, None, fx=scale, fy=scale)
    
    # Add labels
    cv2.putText(original_display, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(undistorted_display, "Undistorted", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Stack horizontally
    comparison = np.hstack([original_display, undistorted_display])
    
    cv2.imshow("Undistortion Comparison", comparison)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save comparison
    output_path = os.path.join(CALIBRATION_DIR, "results", "undistortion_comparison.png")
    cv2.imwrite(output_path, comparison)
    print(f"Saved comparison to: {output_path}")


def interactive_menu():
    """Interactive menu for calibration workflow."""
    print("\n" + "="*60)
    print("CAMERA CALIBRATION TOOL")
    print("="*60)
    print(f"Checkerboard: {CHECKERBOARD_SIZE[0]}x{CHECKERBOARD_SIZE[1]} inner corners")
    print(f"Square size: {SQUARE_SIZE}mm")
    print("="*60)
    
    while True:
        print("\nOptions:")
        print("  1. Capture images from camera")
        print("  2. Extract frames from video")
        print("  3. Load existing images and calibrate")
        print("  4. Demo undistortion on test image")
        print("  5. View current calibration")
        print("  q. Quit")
        
        choice = input("\nEnter choice: ").strip().lower()
        
        if choice == '1':
            camera_id = input("Camera ID (default 0): ").strip()
            camera_id = int(camera_id) if camera_id else 0
            images = capture_calibration_images_from_camera(camera_id)
            if images:
                results = perform_calibration(images)
                if results:
                    save_calibration(results)
        
        elif choice == '2':
            video_path = input("Video path: ").strip()
            interval = input("Frame interval (default 30): ").strip()
            interval = int(interval) if interval else 30
            images = capture_calibration_images_from_video(video_path, interval)
            if images:
                results = perform_calibration(images)
                if results:
                    save_calibration(results)
        
        elif choice == '3':
            images_dir = input(f"Images directory (default: {CALIBRATION_DIR}/images): ").strip()
            images_dir = images_dir if images_dir else None
            images = load_calibration_images(images_dir)
            if images:
                results = perform_calibration(images)
                if results:
                    save_calibration(results)
        
        elif choice == '4':
            image_path = input("Test image path: ").strip()
            demo_undistortion(image_path)
        
        elif choice == '5':
            try:
                camera_matrix, dist_coeffs, image_size = load_calibration()
                print("\nCurrent Calibration:")
                print(f"  Image size: {image_size}")
                print(f"  Camera matrix:\n{camera_matrix}")
                print(f"  Distortion: {dist_coeffs.ravel()}")
            except Exception as e:
                print(f"No calibration found: {e}")
        
        elif choice == 'q':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Try again.")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    interactive_menu()
