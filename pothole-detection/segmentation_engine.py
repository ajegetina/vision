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
                - debug: Boolean to enable debug prints (default: False)
        """
        self.config = config or {}
        self.debug = self.config.get('debug', False)
        # Relax min area to 300px to recover small valid potholes (User noted one at ~410px)
        self.min_area_px = self.config.get('min_area_px', 400)
        # Increase max area to allow for large dominant potholes (e.g. 95% of image)
        self.max_area_px = self.config.get('max_area_px', 2000000)
        self.color_threshold = self.config.get('color_threshold', 120)
        
        # Balanced weights to allow texture/edge to contribute more
        self.color_weight = self.config.get('color_weight', 0.5)
        self.texture_weight = self.config.get('texture_weight', 0.25)
        self.edge_weight = self.config.get('edge_weight', 0.25)
        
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
        # Convert to LAB (Lightness, A=Green-Red, B=Blue-Yellow)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # EXPLICIT COLOR TARGETING (User Feedback: Brown is Pothole, Grey is Road)
        # Instead of statistical deviation (which fails when pothole > road),
        # we define "Ideal Pothole" (Earth) and "Ideal Road" (Grey).
        
        # 1. Road/Grey Suppression
        # Road is neutral: A ~ 128, B ~ 128 (in OpenCV Lab, 128 is neutral 0)
        # Calculate saturation/colorfulness measure
        a_dev = np.abs(a_channel.astype(np.float32) - 128)
        b_dev = np.abs(b_channel.astype(np.float32) - 128)
        saturation = np.sqrt(a_dev**2 + b_dev**2)
        
        # 2. Brown/Earth Enhancement
        # Earth tones are Red-Yellow positive: A > 128, B > 128
        # We want pixels that are significantly "Warm"
        
        # Define "Earth Vector" direction
        # We boost pixels that have A > 128 (Redder) and B > 128 (Yellower)
        earth_score = (a_channel.astype(np.float32) - 128) + (b_channel.astype(np.float32) - 128)
        
        # 3. Combine: High Saturation AND Warm Direction
        # If saturation is low (Grey), it's road -> Score 0
        # If saturation is high but Cool (Blue/Green), it's grass/sky -> Score low/0
        # If saturation is high and Warm (Brown/Orange), it's pothole -> Score High
        
        
        pothole_likelihood = np.zeros_like(l_channel, dtype=np.float32)
        
        # Only consider pixels that are:
        # 1. SIGNIFICANTLY "Warm" (Earth score > 10)
        # 2. NOT too bright (L < 160) - Relaxed to capture light brown potholes (Sprint 3 User Feedback)
        warm_mask = (earth_score > 10) & (l_channel < 160)
        
        # Calculate score only for warm AND dark-ish pixels
        # We require both warmth AND saturation
        scores = saturation[warm_mask] + earth_score[warm_mask]
        pothole_likelihood[warm_mask] = scores
        
        # Also consider VERY DARK regions (Shadows/Deep holes) regardless of color
        # Potholes often have deep shadows where L is very low
        dark_mask = l_channel < 40  # Very dark pixels
        pothole_likelihood[dark_mask] += 60 # Boost dark regions
        
        # Normalize and Threshold
        pothole_likelihood = np.clip(pothole_likelihood, 0, 255).astype(np.uint8)
        
        # Threshold: Relaxed to 25/255 to catch less saturated brown potholes
        _, color_mask = cv2.threshold(pothole_likelihood, 25, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        
        # Close gaps
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel_large)
        
        # Remove small noise
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel_medium)
        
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
        # Optimized: Use vectorized variance calculation instead of generic_filter
        # Var(X) = E[X^2] - (E[X])^2
        lbp_mean = ndimage.uniform_filter(lbp, size=15)
        lbp_sq_mean = ndimage.uniform_filter(lbp**2, size=15)
        lbp_var = lbp_sq_mean - lbp_mean**2
        
        # STATISTICAL THRESHOLDING
        # Potholes are significantly rougher than the average road
        mean_var = np.mean(lbp_var)
        std_var = np.std(lbp_var)
        
        # Use mean + 2*std as threshold
        # This adapts to the general roughness of the road
        threshold_val = mean_var + 2.0 * std_var
        
        texture_mask = (lbp_var > threshold_val).astype(np.uint8) * 255
        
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
            
        Generates edge mask using Canny edge detection + Density Heatmap
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Canny Edge Detection
        # Low threshold: 50, High threshold: 150
        edges = cv2.Canny(blur, 50, 150)
        
        # EDGE DENSITY HEATMAP
        # Instead of just connecting lines, we compute the "density" of edges.
        # High edge density = Rough surface = Pothole.
        # This naturally merges complex fragmented potholes into one blob.
        
        # 1. Compute Density using Gaussian Blur (spreads the "heat" of edges)
        # SUPER HUGE kernel (101x101) to bridge massive gaps and create a unified "roughness map"
        density = cv2.GaussianBlur(edges, (101, 101), 0)
        
        # 2. Threshold: Keep areas with sufficient edge activity
        # If edges are sparse (clean road), density is low -> 0
        # If edges are dense (pothole), density is high -> 255
        # Threshold: Lowered to 10/255 (Extreme sensitivity) to capture smooth potholes
        _, density_mask = cv2.threshold(density, 10, 255, cv2.THRESH_BINARY)
        
        # 3. Clean up - MASSIVE closing
        # We want to merge separate gravel patches into one "bad road" region
        kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
        density_mask = cv2.morphologyEx(density_mask, cv2.MORPH_CLOSE, kernel_clean)
        
        return density_mask
    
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
        
        # Weighted sum
        # REFINED WEIGHTS:
        # Color (0.4): Explicit Earth/Shadow targeting (very reliable now)
        # Edge Density (0.4): Shape definition for large scale
        # Texture (0.2): Supplementary
        w_color = 0.4
        w_texture = 0.2
        w_edge = 0.4
        
        combined = (w_color * color_mask + 
                   w_texture * texture_mask + 
                   w_edge * edge_mask)
        
        # Normalize to 0-255
        combined = np.clip(combined, 0, 255).astype(np.uint8)
        
        # Threshold: Lowered to 0.35 to allow Strong Color (Score 0.4) to pass
        threshold = 0.35
        combined_mask = (combined > (threshold * 255)).astype(np.uint8) * 255
        
        # Morphological cleanup on final mask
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
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        # Fill small holes with closing - AGGRESSIVE allow merging
        kernel_giant = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_giant)
        
        # Final cleanup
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
        
        # Debug prints
        if self.debug:
            total_pixels = image.shape[0] * image.shape[1]
            print(f"    DEBUG: Color mask coverage: {np.count_nonzero(color_mask) / total_pixels * 100:.1f}%")
            print(f"    DEBUG: Texture mask coverage: {np.count_nonzero(texture_mask) / total_pixels * 100:.1f}%")
            print(f"    DEBUG: Edge mask coverage: {np.count_nonzero(edge_mask) / total_pixels * 100:.1f}%")
        
        # Step 2: Combine masks
        combined_mask = self._combine_masks(color_mask, texture_mask, edge_mask)
        if self.debug:
            print(f"    DEBUG: Combined mask coverage: {np.count_nonzero(combined_mask) / total_pixels * 100:.1f}%")
        
        
        # Step 3: Refine mask
        refined_mask = self._refine_mask(combined_mask)
        
        # Step 4: Extract and filter contours
        contours = self._extract_contours(refined_mask)
        
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area_px or area > self.max_area_px:
                if self.debug:
                    print(f"      Rejected: Area {area:.1f} not in range [{self.min_area_px}, {self.max_area_px}]")
                continue
            
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < 0.05:  # Relaxed circularity for merged shapes
                continue
                
            valid_contours.append(contour)

        if self.debug:
            print(f"    DEBUG: Valid contours before merging: {len(valid_contours)}")

        
        # Step 5: Merge nearby contours (Fragmented Pothole Fix)
        # If two contours are close or one is inside another's bounding box, merge them
        
        # Simplify: Just use the filled mask from Step 4 as the source for final contours
        # The aggressive morphological closing in _refine_mask should have already merged them physically
        # So we just re-extract contours from valid_contours check if we need to
        
        # Actually, let's do a bounding box merge on the valid_contours list
        merged_potholes = []
        skip_indices = set()
        
        # Sort by area (largest first) to prioritize dominant potholes
        # We need to compute bounding boxes first
        candidates = []
        for idx, contour in enumerate(valid_contours):
             area_px = cv2.contourArea(contour)
             x, y, w, h = cv2.boundingRect(contour)
             candidates.append({
                 'contour': contour,
                 'area': area_px,
                 'bbox': (x, y, w, h),
                 'center': (x + w/2, y + h/2)
             })
             
        candidates.sort(key=lambda c: c['area'], reverse=True)
        
        final_potholes = []
        
        for i, cand in enumerate(candidates):
            if i in skip_indices:
                continue
                
            current_bbox = cand['bbox']
            current_contour = cand['contour']
            current_area = cand['area']
            
            # Check for nearby smaller potholes to merge
            # A simple heuristic: if distance between centers is small relative to sizes
            for j in range(i + 1, len(candidates)):
                if j in skip_indices:
                    continue
                    
                other = candidates[j]
                
                # Check for overlap or closeness
                # Expand box by 300px buffer (Very Aggressive merging for full-frame potholes)
                buffer = 300
                box1 = (current_bbox[0]-buffer, current_bbox[1]-buffer, 
                        current_bbox[2]+2*buffer, current_bbox[3]+2*buffer)
                box2 = other['bbox']
                
                # Intersection check
                x_overlap = max(0, min(box1[0]+box1[2], box2[0]+box2[2]) - max(box1[0], box2[0]))
                y_overlap = max(0, min(box1[1]+box1[3], box2[1]+box2[3]) - max(box1[1], box2[1]))
                
                if x_overlap > 0 and y_overlap > 0:
                    # They are close/overlapping -> MERGE
                    # We can't easily merge numpy contours without redrawing
                    # But since we just want to report ONE pothole, we keeping the largest is a good proxy 
                    # for "Dominant Pothole", but let's sum the area to be accurate.
                    
                    # Better approach: Don't just skip, but visually we might want to keep the largest 
                    # and assume it represents the cluster.
                    # Or, realistically, if they are that close, the morphological close usually merged them.
                    # If it didn't, they are distinct enough. 
                    # User said: "Should be one large pothole... #1 is not valid"
                    
                    # Let's just suppress the smaller one if it's very close
                    skip_indices.add(j)
                    # Optionally add area to current (approximate)
                    current_area += other['area']

            # Compute centroid
            M = cv2.moments(current_contour)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx, cy = 0, 0
            
            final_potholes.append({
                'id': len(final_potholes) + 1,
                'contour': current_contour,
                'area_px': current_area,
                'centroid': (cx, cy),
                'bounding_box': current_bbox
            })
            
        return final_potholes
    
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
    config = {'debug': args.debug}
    engine = SegmentationEngine(config=config)
    
    print("\n" + "="*60)
    print("SEGMENTATION ENGINE - Sprint 3")
    print("="*60)
    
    os.makedirs(args.output, exist_ok=True)
    
    print(f"\nProcessing images from: {args.input}")
    print(f"Saving results to: {args.output}")
    print("-" * 60)
    
    total_potholes = 0
    
    # Handle single file or directory
    if os.path.isfile(args.input):
        files = [os.path.basename(args.input)]
        input_dir = os.path.dirname(args.input)
    else:
        files = sorted(os.listdir(args.input))
        input_dir = args.input

    for filename in files:
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(input_dir, filename)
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
