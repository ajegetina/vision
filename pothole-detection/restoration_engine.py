"""
Restoration Engine for Sprint-2
================================

This module provides image restoration capabilities for pothole detection:
1. Motion blur detection and deblurring
2. Shadow removal using Multi-Scale Retinex (Land & McCann, 1971)
3. Rolling shutter correction
4. Frame stabilization

Usage:
    from restoration_engine import RestorationEngine
    
    engine = RestorationEngine()
    restored_frame = engine.restore(frame)
"""

import cv2
import numpy as np
from scipy import ndimage
from skimage import restoration
import os


class RestorationEngine:
    """
    Main restoration engine for processing road imagery.
    
    Applies a pipeline of image enhancement techniques to clean up
    shaky, shadowy, and blurry frames from dashboard camera footage.
    """
    
    def __init__(self, config=None):
        """
        Initialize restoration engine with optional configuration.
        
        Args:
            config: Dictionary with optional settings:
                - blur_threshold: Laplacian variance threshold (default: 100)
                - retinex_scales: Gaussian scales for MSR (default: [30, 100, 300])
                - shadow_strength: How aggressive shadow removal is (0-1, default: 0.5)
                - deblur_strength: Deblurring intensity (0-1, default: 0.3)
                - denoise_strength: Post-Retinex denoising (default: 7)
        """
        self.config = config or {}
        self.blur_threshold = self.config.get('blur_threshold', 100)
        self.retinex_scales = self.config.get('retinex_scales', [30, 100, 300])
        self.shadow_strength = self.config.get('shadow_strength', 0.5)
        self.deblur_strength = self.config.get('deblur_strength', 0.5)
        
        # Stabilization state
        self.prev_frame = None
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    
    # =========================================================================
    # BLUR DETECTION AND DEBLURRING
    # =========================================================================
    
    def detect_blur(self, image):
        """
        Detect motion blur using Laplacian variance.
        
        Args:
            image: Input BGR image
            
        Returns:
            Tuple of (blur_metric, is_blurry)
            Higher metric = sharper image
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        is_blurry = laplacian_var < self.blur_threshold
        return laplacian_var, is_blurry
    
    def deblur(self, image):
        """
        Apply deblurring to reduce motion blur.
        
        Uses a combination of unsharp masking for mild blur
        and Wiener deconvolution for severe blur.
        
        Args:
            image: Input BGR image
            
        Returns:
            Deblurred image
        """
        blur_metric, is_blurry = self.detect_blur(image)
        
        if not is_blurry:
            # Image is sharp enough, apply light enhancement only
            return self._unsharp_mask(image, strength=0.3)
        
        # For blurry images, apply stronger deblurring
        if blur_metric > self.blur_threshold * 0.5:
            # Mild blur - use unsharp masking
            return self._unsharp_mask(image, strength=self.deblur_strength)
        else:
            # Severe blur - use Wiener deconvolution
            return self._wiener_deblur(image)
    
    def _unsharp_mask(self, image, strength=0.5, kernel_size=5):
        """
        Apply unsharp masking for edge enhancement.
        
        Args:
            image: Input image
            strength: Enhancement strength (0-1)
            kernel_size: Gaussian blur kernel size
            
        Returns:
            Sharpened image
        """
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    
    def _wiener_deblur(self, image, psf_size=5):
        """
        Apply Wiener deconvolution for motion blur removal.
        
        Args:
            image: Input BGR image
            psf_size: Point spread function size
            
        Returns:
            Deblurred image
        """
        # Create motion blur PSF (point spread function)
        psf = np.zeros((psf_size, psf_size))
        psf[psf_size // 2, :] = 1 / psf_size  # Horizontal motion blur
        
        result_channels = []
        for i in range(3):
            channel = image[:, :, i].astype(np.float64) / 255.0
            # Apply Wiener filter
            deblurred = restoration.wiener(channel, psf, balance=0.1)
            deblurred = np.clip(deblurred * 255, 0, 255).astype(np.uint8)
            result_channels.append(deblurred)
        
        return cv2.merge(result_channels)
    
    # =========================================================================
    # SHADOW REMOVAL (RETINEX)
    # =========================================================================
    
    def _detect_shadows(self, image):
        """
        Detect if image has significant shadow regions.
        
        Returns:
            Tuple of (has_shadows, shadow_intensity)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Compute local brightness variation
        # High variation suggests shadows
        brightness_std = gray.std()
        
        # Check for bimodal histogram (shadows create two peaks)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        
        # Images with std < 30 are quite uniform (no shadows)
        # Images with std > 50 likely have shadows or strong contrast
        has_shadows = brightness_std > 35
        shadow_intensity = min(brightness_std / 50.0, 1.0)
        
        return has_shadows, shadow_intensity
    
    def remove_shadows(self, image):
        """
        Remove shadows using Multi-Scale Retinex (MSR).
        
        Based on Land & McCann (1971): I(x,y) = L(x,y) × R(x,y)
        We extract reflectance R by removing illumination L.
        
        Automatically detects if shadow removal is needed to avoid
        over-processing uniform images.
        
        Args:
            image: Input BGR image
            
        Returns:
            Shadow-free image with normalized lighting
        """
        has_shadows, shadow_intensity = self._detect_shadows(image)
        
        if not has_shadows:
            # Uniform image - just apply CLAHE for mild enhancement
            return self._apply_clahe(image)
        
        # Scale shadow strength based on detected shadow intensity
        effective_strength = self.shadow_strength * shadow_intensity
        return self._multi_scale_retinex(image, self.retinex_scales, effective_strength)
    
    def _apply_clahe(self, image):
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        for mild enhancement on uniform images.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def _single_scale_retinex(self, image, sigma):
        """
        Apply Single Scale Retinex (SSR).
        
        Args:
            image: Input image (single channel, float)
            sigma: Gaussian blur sigma
            
        Returns:
            Retinex-processed image
        """
        # Avoid log(0) by adding small epsilon
        image = np.maximum(image, 1.0)
        
        # Estimate illumination with Gaussian blur
        blur = cv2.GaussianBlur(image, (0, 0), sigma)
        blur = np.maximum(blur, 1.0)
        
        # Retinex: log(R) = log(I) - log(L)
        retinex = np.log10(image) - np.log10(blur)
        
        return retinex
    
    def _multi_scale_retinex(self, image, scales, strength=None):
        """
        Apply Multi-Scale Retinex (MSR) for robust shadow removal.
        
        Uses multiple scales to capture both fine and coarse illumination.
        
        Args:
            image: Input BGR image
            scales: List of Gaussian sigma values
            strength: Optional override for shadow_strength
            
        Returns:
            MSR-processed image
        """
        if strength is None:
            strength = self.shadow_strength
            
        # Convert to float
        image_float = image.astype(np.float64)
        
        # Process each channel
        result_channels = []
        for i in range(3):
            channel = image_float[:, :, i]
            
            # Average SSR across all scales
            msr = np.zeros_like(channel)
            for sigma in scales:
                msr += self._single_scale_retinex(channel, sigma)
            msr /= len(scales)
            
            result_channels.append(msr)
        
        # Stack channels
        msr_image = cv2.merge(result_channels)
        
        # Normalize to 0-255 range with color restoration
        msr_image = self._normalize_retinex(msr_image, image)
        
        # Blend with original based on strength
        result = cv2.addWeighted(
            image.astype(np.float64), 1 - strength,
            msr_image.astype(np.float64), strength,
            0
        )
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        # Apply bilateral filter to reduce noise while preserving edges
        denoise_strength = self.config.get('denoise_strength', 7)
        if denoise_strength > 0:
            result = cv2.bilateralFilter(result, d=9, sigmaColor=denoise_strength*10, sigmaSpace=denoise_strength)
        
        return result
    
    def _normalize_retinex(self, msr_image, original):
        """
        Normalize Retinex output to maintain natural colors.
        
        Args:
            msr_image: MSR-processed image (in log domain)
            original: Original image for color reference
            
        Returns:
            Normalized image in 0-255 range
        """
        # Normalize each channel independently
        result_channels = []
        for i in range(3):
            channel = msr_image[:, :, i]
            
            # Stretch to 0-1 using percentile clipping
            p2, p98 = np.percentile(channel, (2, 98))
            if p98 - p2 > 0:
                normalized = (channel - p2) / (p98 - p2)
            else:
                normalized = channel - channel.min()
            
            normalized = np.clip(normalized * 255, 0, 255)
            result_channels.append(normalized)
        
        return cv2.merge(result_channels)
    
    # =========================================================================
    # ROLLING SHUTTER CORRECTION
    # =========================================================================
    
    def correct_rolling_shutter(self, image):
        """
        Correct rolling shutter distortion.
        
        Detects vertical line skew and applies correction.
        For road images, this is typically minimal.
        
        Args:
            image: Input BGR image
            
        Returns:
            Corrected image
        """
        # Detect vertical edges
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Detect lines using Hough transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                                minLineLength=50, maxLineGap=10)
        
        if lines is None or len(lines) < 3:
            return image  # Not enough lines to estimate shear
        
        # Find near-vertical lines and measure their angle
        vertical_angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(x2 - x1) < 20:  # Near-vertical
                angle = np.arctan2(x2 - x1, y2 - y1)
                vertical_angles.append(angle)
        
        if len(vertical_angles) < 2:
            return image  # No clear vertical lines
        
        # Estimate average shear
        avg_shear = np.median(vertical_angles)
        
        # If shear is minimal, skip correction
        if abs(avg_shear) < 0.02:  # Less than ~1 degree
            return image
        
        # Apply shear correction
        h, w = image.shape[:2]
        shear_matrix = np.array([
            [1, -avg_shear, avg_shear * h / 2],
            [0, 1, 0]
        ], dtype=np.float32)
        
        corrected = cv2.warpAffine(image, shear_matrix, (w, h),
                                   borderMode=cv2.BORDER_REPLICATE)
        
        return corrected
    
    # =========================================================================
    # STABILIZATION
    # =========================================================================
    
    def stabilize(self, image):
        """
        Stabilize frame relative to previous frame.
        
        Uses ORB features to track motion between frames.
        
        Args:
            image: Input BGR image
            
        Returns:
            Stabilized image
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        
        if self.prev_frame is None or self.prev_descriptors is None:
            # First frame - save and return as-is
            self.prev_frame = image.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return image
        
        if descriptors is None or len(keypoints) < 4:
            # Not enough features
            return image
        
        # Match features
        try:
            matches = self.bf_matcher.match(self.prev_descriptors, descriptors)
            matches = sorted(matches, key=lambda x: x.distance)[:50]
        except cv2.error:
            return image
        
        if len(matches) < 4:
            return image
        
        # Extract matched points
        prev_pts = np.float32([self.prev_keypoints[m.queryIdx].pt for m in matches])
        curr_pts = np.float32([keypoints[m.trainIdx].pt for m in matches])
        
        # Estimate affine transformation
        try:
            transform, inliers = cv2.estimateAffinePartial2D(curr_pts, prev_pts)
        except cv2.error:
            return image
        
        if transform is None:
            return image
        
        # Apply stabilization with reduced motion (smooth)
        # Blend with identity to avoid over-correction
        identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        smooth_transform = 0.5 * transform + 0.5 * identity
        
        h, w = image.shape[:2]
        stabilized = cv2.warpAffine(image, smooth_transform, (w, h),
                                    borderMode=cv2.BORDER_REPLICATE)
        
        # Update state
        self.prev_frame = image.copy()
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors
        
        return stabilized
    
    def reset_stabilization(self):
        """Reset stabilization state (call when starting new video)."""
        self.prev_frame = None
        self.prev_keypoints = None
        self.prev_descriptors = None
    
    # =========================================================================
    # MAIN RESTORATION PIPELINE
    # =========================================================================
    
    def restore(self, image, apply_stabilization=False):
        """
        Apply full restoration pipeline to an image.
        
        Pipeline order: [Stabilize] → Rolling Shutter → Deblur → Shadow Removal
        
        Args:
            image: Input BGR image
            apply_stabilization: Whether to apply frame stabilization
                                (set True for video processing)
            
        Returns:
            Restored image
        """
        result = image.copy()
        
        # 1. Stabilization (optional, for video sequences)
        if apply_stabilization:
            result = self.stabilize(result)
        
        # 2. Rolling shutter correction
        result = self.correct_rolling_shutter(result)
        
        # 3. Motion blur reduction
        result = self.deblur(result)
        
        # 4. Shadow removal
        result = self.remove_shadows(result)
        
        return result
    
    def restore_batch(self, images, apply_stabilization=True):
        """
        Restore a batch of images (video frames).
        
        Args:
            images: List of BGR images
            apply_stabilization: Apply temporal stabilization
            
        Returns:
            List of restored images
        """
        self.reset_stabilization()
        
        restored = []
        for img in images:
            restored.append(self.restore(img, apply_stabilization))
        
        return restored


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def compute_quality_metrics(original, restored):
    """
    Compute quality metrics to compare original vs restored.
    
    Args:
        original: Original image
        restored: Restored image
        
    Returns:
        Dictionary with quality metrics
    """
    # Convert to grayscale
    orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    rest_gray = cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY)
    
    # Sharpness (Laplacian variance)
    orig_sharpness = cv2.Laplacian(orig_gray, cv2.CV_64F).var()
    rest_sharpness = cv2.Laplacian(rest_gray, cv2.CV_64F).var()
    
    # Brightness std (lower = more uniform lighting)
    orig_brightness_std = orig_gray.std()
    rest_brightness_std = rest_gray.std()
    
    # Contrast (difference between brightest and darkest regions)
    orig_contrast = orig_gray.max() - orig_gray.min()
    rest_contrast = rest_gray.max() - rest_gray.min()
    
    return {
        'original_sharpness': orig_sharpness,
        'restored_sharpness': rest_sharpness,
        'sharpness_improvement': rest_sharpness - orig_sharpness,
        'original_brightness_std': orig_brightness_std,
        'restored_brightness_std': rest_brightness_std,
        'original_contrast': orig_contrast,
        'restored_contrast': rest_contrast
    }


def create_comparison_image(original, restored, metrics=None):
    """
    Create a side-by-side comparison image.
    
    Args:
        original: Original image
        restored: Restored image
        metrics: Optional quality metrics to display
        
    Returns:
        Comparison image
    """
    h, w = original.shape[:2]
    
    # Create comparison canvas
    comparison = np.zeros((h, w * 2 + 20, 3), dtype=np.uint8)
    comparison[:, :w] = original
    comparison[:, w+20:] = restored
    comparison[:, w:w+20] = 128  # Gray separator
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(comparison, "Original", (10, 30), font, 0.8, (255, 255, 255), 2)
    cv2.putText(comparison, "Restored", (w + 30, 30), font, 0.8, (255, 255, 255), 2)
    
    # Add metrics if provided
    if metrics:
        y = 60
        for key, value in metrics.items():
            if 'improvement' in key.lower():
                text = f"{key}: {value:+.1f}"
                cv2.putText(comparison, text, (10, y), font, 0.5, (0, 255, 0), 1)
                y += 20
    
    return comparison


# =============================================================================
# MAIN - Demo and Testing
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Road Image Restoration Engine")
    parser.add_argument('--input', '-i', type=str, 
                        default='pothole-frames',
                        help='Input directory with images')
    parser.add_argument('--output', '-o', type=str,
                        default='pothole-frames-restored',
                        help='Output directory for restored images')
    parser.add_argument('--test-blur', action='store_true',
                        help='Test blur detection on input images')
    parser.add_argument('--compare', action='store_true',
                        help='Generate comparison images')
    
    args = parser.parse_args()
    
    # Initialize engine
    engine = RestorationEngine()
    
    print("\n" + "="*60)
    print("RESTORATION ENGINE - Sprint 2")
    print("="*60)
    
    if args.test_blur:
        # Test blur detection
        print("\nBlur Detection Test:")
        print("-" * 40)
        
        for filename in sorted(os.listdir(args.input)):
            if filename.endswith(('.jpg', '.png', '.jpeg')):
                path = os.path.join(args.input, filename)
                image = cv2.imread(path)
                if image is not None:
                    blur_metric, is_blurry = engine.detect_blur(image)
                    status = "BLURRY" if is_blurry else "SHARP"
                    print(f"  {filename}: {blur_metric:.1f} ({status})")
    
    else:
        # Process images
        os.makedirs(args.output, exist_ok=True)
        
        if args.compare:
            os.makedirs('restoration_results', exist_ok=True)
        
        print(f"\nProcessing images from: {args.input}")
        print(f"Saving restored images to: {args.output}")
        print("-" * 40)
        
        for filename in sorted(os.listdir(args.input)):
            if filename.endswith(('.jpg', '.png', '.jpeg')):
                path = os.path.join(args.input, filename)
                image = cv2.imread(path)
                
                if image is None:
                    print(f"  [SKIP] {filename} - Could not read")
                    continue
                
                # Restore
                restored = engine.restore(image, apply_stabilization=False)
                
                # Save
                output_path = os.path.join(args.output, filename)
                cv2.imwrite(output_path, restored)
                
                # Compute metrics
                metrics = compute_quality_metrics(image, restored)
                
                print(f"  [OK] {filename}")
                print(f"       Sharpness: {metrics['original_sharpness']:.1f} → {metrics['restored_sharpness']:.1f}")
                
                # Create comparison if requested
                if args.compare:
                    comparison = create_comparison_image(image, restored, metrics)
                    comp_path = os.path.join('restoration_results', f'compare_{filename}')
                    cv2.imwrite(comp_path, comparison)
        
        print("\n" + "="*60)
        print("Restoration complete!")
        print("="*60)
