"""
Segmentation Engine for Sprint-3
=================================

This module provides pothole detection and segmentation from restored road images.

Features:
1. Multi-feature segmentation (color + texture + edge)
2. Pothole candidate filtering
3. Contour extraction with unique IDs

Usage:
    from segmentation_engine import SegmentationEngine
    
    engine = SegmentationEngine()
    potholes = engine.detect_potholes(restored_image)
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from scipy import ndimage
import os


class SegmentationEngine:
    """
    Pothole segmentation using multi-feature analysis.
    
    Combines color, texture, and edge information to distinguish
    potholes from dark asphalt patches.
    """
    
    def __init__(self, config=None):
        """
        Initialize segmentation engine.
        
        Args:
            config: Dictionary with optional settings:
                - min_area_px: Minimum pothole area in pixels (default: 500)
                - max_area_px: Maximum pothole area in pixels (default: 50000)
                - color_threshold: LAB L-channel threshold (default: 120)
                - texture_weight: Weight for texture feature (default: 0.3)
                - edge_weight: Weight for edge feature (default: 0.3)
                - color_weight: Weight for color feature (default: 0.4)
        """
        self.config = config or {}
        self.min_area_px = self.config.get('min_area_px', 500)
        self.max_area_px = self.config.get('max_area_px', 50000)
        self.color_threshold = self.config.get('color_threshold', 120)
        self.texture_weight = self.config.get('texture_weight', 0.15)
        self.edge_weight = self.config.get('edge_weight', 0.15)
        self.color_weight = self.config.get('color_weight', 0.7)
        
        # LBP parameters
        self.lbp_radius = 3
        self.lbp_n_points = 8 * self.lbp_radius
    
    # =========================================================================
    # COLOR-BASED SEGMENTATION
    # =========================================================================
    
    def _color_mask(self, image):
        """
        Create initial mask based on color anomalies (both lighter AND darker).
        
        Potholes can appear:
        - Darker than road (empty holes showing depth)
        - Lighter than road (filled with dirt, sand, debris - COMMON in Africa)
        - Different COLOR than road (brown/tan dirt vs gray asphalt)
        
        We detect regions that deviate from the road surface in LAB color space.
        A/B channels are important for detecting tan/brown potholes.
        
        Args:
            image: Input BGR image
            
        Returns:
            Binary mask (255 = potential pothole, 0 = road)
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0].astype(np.float32)
        a_channel = lab[:, :, 1].astype(np.float32)  # Green-red axis
        b_channel = lab[:, :, 2].astype(np.float32)  # Blue-yellow axis
        
        # Compute road statistics (assume most of image is road)
        l_median = np.median(l_channel)
        a_median = np.median(a_channel)
        b_median = np.median(b_channel)
        
        # Compute standard deviations for adaptive thresholding
        l_std = np.std(l_channel)
        a_std = np.std(a_channel)
        b_std = np.std(b_channel)
        
        # Compute normalized deviations (how many std devs from median)
        l_deviation = np.abs(l_channel - l_median) / max(l_std, 1)
        a_deviation = np.abs(a_channel - a_median) / max(a_std, 1)
        b_deviation = np.abs(b_channel - b_median) / max(b_std, 1)
        
        # Combined color deviation with EQUAL WEIGHTING
        # A/B channels are crucial for detecting tan/brown potholes vs gray road
        color_deviation = (l_deviation + a_deviation + b_deviation) / 3.0
        
        # Normalize to 0-255
        color_deviation_norm = cv2.normalize(color_deviation, None, 0, 255, cv2.NORM_MINMAX)
        
        # Use percentile-based threshold (top 15% of deviations)
        threshold_val = np.percentile(color_deviation_norm, 85)
        threshold_val = max(threshold_val, 30)  # Minimum threshold
        
        color_mask = (color_deviation_norm > threshold_val).astype(np.uint8) * 255
        
        # Apply morphological operations - use larger kernels to capture full pothole
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        
        # Close gaps within pothole regions
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel_large)
        
        # Remove small noise
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel_small)
        
        return color_mask
    
    # =========================================================================
    # TEXTURE-BASED SEGMENTATION (LBP)
    # =========================================================================
    
    def _texture_mask(self, image):
        """
        Create mask based on texture analysis using Local Binary Patterns.
        
        Potholes have irregular, rough texture with high LBP variance.
        
        Args:
            image: Input BGR image
            
        Returns:
            Texture score map (higher = more irregular texture)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Compute LBP
        lbp = local_binary_pattern(
            gray, self.lbp_n_points, self.lbp_radius, method='uniform'
        )
        
        # Compute local variance of LBP (potholes have high variance)
        lbp_var = ndimage.generic_filter(lbp, np.var, size=15)
        
        # Normalize to 0-255
        lbp_var_norm = cv2.normalize(lbp_var, None, 0, 255, cv2.NORM_MINMAX)
        
        # Threshold high-variance regions
        _, texture_mask = cv2.threshold(
            lbp_var_norm.astype(np.uint8), 0, 255, 
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        return texture_mask
    
    # =========================================================================
    # EDGE-BASED SEGMENTATION
    # =========================================================================
    
    def _edge_mask(self, image):
        """
        Create mask based on edge density.
        
        Potholes have rough, textured boundaries with many edges.
        
        Args:
            image: Input BGR image
            
        Returns:
            Edge density map
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Detect edges using Canny
        edges = cv2.Canny(blurred, 30, 100)
        
        # Compute local edge density using dilation
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        edge_density = cv2.dilate(edges, kernel, iterations=1)
        
        # Fill holes in edge regions
        edge_density = cv2.morphologyEx(edge_density, cv2.MORPH_CLOSE, kernel)
        
        return edge_density
    
    # =========================================================================
    # COMBINED SEGMENTATION
    # =========================================================================
    
    def _combine_masks(self, color_mask, texture_mask, edge_mask):
        """
        Combine all feature masks using weighted voting.
        
        Args:
            color_mask: Color-based binary mask
            texture_mask: Texture-based binary mask
            edge_mask: Edge-based binary mask
            
        Returns:
            Combined binary mask
        """
        # Normalize all masks to 0-1
        color_norm = color_mask.astype(np.float32) / 255.0
        texture_norm = texture_mask.astype(np.float32) / 255.0
        edge_norm = edge_mask.astype(np.float32) / 255.0
        
        # Weighted combination
        combined = (
            self.color_weight * color_norm +
            self.texture_weight * texture_norm +
            self.edge_weight * edge_norm
        )
        
        # Threshold at 0.5 (majority voting)
        threshold = 0.4  # Slightly lower to catch more candidates
        combined_mask = (combined > threshold).astype(np.uint8) * 255
        
        return combined_mask
    
    def _refine_mask(self, mask):
        """
        Refine the combined mask using morphological operations.
        
        Args:
            mask: Binary mask
            
        Returns:
            Refined binary mask
        """
        # Remove small noise with opening
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        # Fill small holes with closing
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium)
        
        # Remove isolated pixels
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        return mask
    
    # =========================================================================
    # CONTOUR EXTRACTION AND FILTERING
    # =========================================================================
    
    def _extract_contours(self, mask):
        """
        Extract contours from binary mask.
        
        Args:
            mask: Binary mask
            
        Returns:
            List of contours
        """
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours
    
    def _filter_contours(self, contours):
        """
        Filter contours based on area and shape criteria.
        
        Args:
            contours: List of contours
            
        Returns:
            Filtered list of valid pothole contours
        """
        valid_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Area filter
            if area < self.min_area_px or area > self.max_area_px:
                continue
            
            # Compute circularity (compactness)
            # Circularity = 4π × Area / Perimeter²
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
                
            circularity = 4 * np.pi * area / (perimeter ** 2)
            
            # Potholes are somewhat circular (not too elongated)
            # But can be irregular, so use loose threshold
            if circularity < 0.1:  # Very elongated shapes
                continue
            
            valid_contours.append(contour)
        
        return valid_contours
    
    # =========================================================================
    # MAIN DETECTION PIPELINE
    # =========================================================================
    
    def detect_potholes(self, image):
        """
        Detect potholes in an image.
        
        Args:
            image: Input BGR image (restored from Sprint 2)
            
        Returns:
            List of detected potholes, each as dict:
            {
                'id': int,
                'contour': np.array,
                'area_px': float,
                'centroid': (x, y),
                'bounding_box': (x, y, w, h)
            }
        """
        # Step 1: Generate feature masks
        color_mask = self._color_mask(image)
        texture_mask = self._texture_mask(image)
        edge_mask = self._edge_mask(image)
        
        # Step 2: Combine masks
        combined_mask = self._combine_masks(color_mask, texture_mask, edge_mask)
        
        # Step 3: Refine mask
        refined_mask = self._refine_mask(combined_mask)
        
        # Step 4: Extract and filter contours
        contours = self._extract_contours(refined_mask)
        valid_contours = self._filter_contours(contours)
        
        # Step 5: Create pothole objects
        potholes = []
        for idx, contour in enumerate(valid_contours, start=1):
            # Compute area
            area_px = cv2.contourArea(contour)
            
            # Compute centroid
            M = cv2.moments(contour)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx, cy = 0, 0
            
            # Compute bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            potholes.append({
                'id': idx,
                'contour': contour,
                'area_px': area_px,
                'centroid': (cx, cy),
                'bounding_box': (x, y, w, h)
            })
        
        return potholes
    
    def get_segmentation_mask(self, image):
        """
        Get the full segmentation mask for visualization.
        
        Args:
            image: Input BGR image
            
        Returns:
            Tuple of (final_mask, color_mask, texture_mask, edge_mask)
        """
        color_mask = self._color_mask(image)
        texture_mask = self._texture_mask(image)
        edge_mask = self._edge_mask(image)
        combined_mask = self._combine_masks(color_mask, texture_mask, edge_mask)
        refined_mask = self._refine_mask(combined_mask)
        
        return refined_mask, color_mask, texture_mask, edge_mask


# =============================================================================
# VISUALIZATION UTILITIES
# =============================================================================

def draw_potholes(image, potholes, show_ids=True, show_areas=False):
    """
    Draw detected potholes on an image.
    
    Args:
        image: Input BGR image
        potholes: List of pothole dicts from detect_potholes()
        show_ids: Whether to show pothole IDs
        show_areas: Whether to show areas (in px)
        
    Returns:
        Annotated image
    """
    annotated = image.copy()
    
    for pothole in potholes:
        contour = pothole['contour']
        cx, cy = pothole['centroid']
        pothole_id = pothole['id']
        area = pothole['area_px']
        
        # Draw contour
        cv2.drawContours(annotated, [contour], -1, (0, 255, 0), 2)
        
        # Draw centroid
        cv2.circle(annotated, (cx, cy), 5, (0, 0, 255), -1)
        
        # Draw ID
        if show_ids:
            cv2.putText(
                annotated, f"#{pothole_id}", 
                (cx + 10, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
        
        # Draw area
        if show_areas:
            cv2.putText(
                annotated, f"{area:.0f}px²",
                (cx + 10, cy + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1
            )
    
    return annotated


def create_debug_visualization(image, masks, potholes):
    """
    Create a debug visualization showing all processing steps.
    
    Args:
        image: Original image
        masks: Tuple of (final, color, texture, edge) masks
        potholes: List of detected potholes
        
    Returns:
        Debug visualization image
    """
    final_mask, color_mask, texture_mask, edge_mask = masks
    h, w = image.shape[:2]
    
    # Create 2x3 grid
    thumb_w, thumb_h = w // 2, h // 2
    grid = np.zeros((thumb_h * 2, thumb_w * 3, 3), dtype=np.uint8)
    
    # Resize and place images
    def resize_place(img, row, col, is_color=True):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        resized = cv2.resize(img, (thumb_w, thumb_h))
        y = row * thumb_h
        x = col * thumb_w
        grid[y:y+thumb_h, x:x+thumb_w] = resized
    
    resize_place(image, 0, 0)  # Original
    resize_place(color_mask, 0, 1)  # Color mask
    resize_place(texture_mask, 0, 2)  # Texture mask
    resize_place(edge_mask, 1, 0)  # Edge mask
    resize_place(final_mask, 1, 1)  # Combined mask
    resize_place(draw_potholes(image, potholes), 1, 2)  # Result
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels = ['Original', 'Color', 'Texture', 'Edge', 'Combined', 'Result']
    positions = [(10, 25), (thumb_w + 10, 25), (2*thumb_w + 10, 25),
                 (10, thumb_h + 25), (thumb_w + 10, thumb_h + 25), 
                 (2*thumb_w + 10, thumb_h + 25)]
    
    for label, pos in zip(labels, positions):
        cv2.putText(grid, label, pos, font, 0.7, (0, 255, 0), 2)
    
    return grid


# =============================================================================
# MAIN - Demo and Testing
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Pothole Segmentation Engine")
    parser.add_argument('--input', '-i', type=str,
                        default='pothole-frames-restored',
                        help='Input directory with restored images')
    parser.add_argument('--output', '-o', type=str,
                        default='segmentation_results',
                        help='Output directory for visualizations')
    parser.add_argument('--debug', action='store_true',
                        help='Generate debug visualizations')
    
    args = parser.parse_args()
    
    # Initialize engine
    engine = SegmentationEngine()
    
    print("\n" + "="*60)
    print("SEGMENTATION ENGINE - Sprint 3")
    print("="*60)
    
    os.makedirs(args.output, exist_ok=True)
    
    print(f"\nProcessing images from: {args.input}")
    print(f"Saving results to: {args.output}")
    print("-" * 60)
    
    total_potholes = 0
    
    for filename in sorted(os.listdir(args.input)):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(args.input, filename)
            image = cv2.imread(path)
            
            if image is None:
                print(f"  [SKIP] {filename} - Could not read")
                continue
            
            # Detect potholes
            potholes = engine.detect_potholes(image)
            total_potholes += len(potholes)
            
            print(f"  [OK] {filename}: {len(potholes)} pothole(s) detected")
            
            # Save annotated image
            annotated = draw_potholes(image, potholes, show_ids=True, show_areas=True)
            output_path = os.path.join(args.output, f'detected_{filename}')
            cv2.imwrite(output_path, annotated)
            
            # Save debug visualization if requested
            if args.debug:
                masks = engine.get_segmentation_mask(image)
                debug_img = create_debug_visualization(image, masks, potholes)
                debug_path = os.path.join(args.output, f'debug_{filename}')
                cv2.imwrite(debug_path, debug_img)
    
    print("-" * 60)
    print(f"Total potholes detected: {total_potholes}")
    print("="*60 + "\n")
