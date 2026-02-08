"""
Area Calculator for Sprint-3
=============================

Implements Green's Theorem for precise polygon area calculation.
Based on Brlek et al. (2005) - referenced in PROSIT document.

Scale calibration: 10 pixels = 1 cm (from Sprint-1 IPM)
Therefore: 100 pixels² = 1 cm²

Usage:
    from area_calculator import AreaCalculator
    
    calc = AreaCalculator(pixels_per_cm=10)
    area_cm2 = calc.contour_area_cm2(contour)
"""

import numpy as np
import cv2


class AreaCalculator:
    """
    Area calculation using Green's Theorem.
    
    Green's Theorem states that for a closed polygon with vertices
    (x₀,y₀), (x₁,y₁), ..., (xₙ,yₙ):
    
    Area = 0.5 × |Σᵢ (xᵢ × yᵢ₊₁ - xᵢ₊₁ × yᵢ)|
    
    This is also known as the Shoelace formula.
    """
    
    def __init__(self, pixels_per_cm=10):
        """
        Initialize area calculator.
        
        Args:
            pixels_per_cm: Scale factor from Sprint-1 IPM (default: 10)
                           10 pixels = 1 cm
        """
        self.pixels_per_cm = pixels_per_cm
        self.px2_to_cm2 = 1.0 / (pixels_per_cm ** 2)  # 0.01 for default
    
    def polygon_area_green(self, vertices):
        """
        Calculate polygon area using Green's Theorem (Shoelace formula).
        
        This is the discrete form of Green's Theorem:
        Area = 0.5 × |Σᵢ (xᵢ × yᵢ₊₁ - xᵢ₊₁ × yᵢ)|
        
        Args:
            vertices: Numpy array of shape (N, 2) containing (x, y) coordinates
            
        Returns:
            Area in pixels squared
        """
        n = len(vertices)
        if n < 3:
            return 0.0
        
        # Ensure we have a closed polygon
        # (wrap around: last vertex connects to first)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            # Shoelace formula: x_i * y_{i+1} - x_{i+1} * y_i
            area += vertices[i, 0] * vertices[j, 1]
            area -= vertices[j, 0] * vertices[i, 1]
        
        return abs(area) / 2.0
    
    def contour_area_px(self, contour):
        """
        Calculate area of an OpenCV contour in pixels.
        
        Args:
            contour: OpenCV contour (from cv2.findContours)
            
        Returns:
            Area in pixels squared
        """
        # OpenCV contours have shape (N, 1, 2)
        # Reshape to (N, 2)
        vertices = contour.reshape(-1, 2)
        return self.polygon_area_green(vertices)
    
    def contour_area_cv(self, contour):
        """
        Calculate area using OpenCV's built-in function.
        
        This uses cv2.contourArea which also uses Green's theorem internally.
        Provided for comparison/validation.
        
        Args:
            contour: OpenCV contour
            
        Returns:
            Area in pixels squared
        """
        return cv2.contourArea(contour)
    
    def contour_area_cm2(self, contour, method='green'):
        """
        Calculate area in cm² using specified method.
        
        Args:
            contour: OpenCV contour
            method: 'green' for our implementation, 'opencv' for cv2.contourArea
            
        Returns:
            Area in cm²
        """
        if method == 'green':
            area_px = self.contour_area_px(contour)
        else:
            area_px = self.contour_area_cv(contour)
        
        return area_px * self.px2_to_cm2
    
    def centroid(self, contour):
        """
        Calculate centroid of a contour.
        
        Args:
            contour: OpenCV contour
            
        Returns:
            Tuple (x, y) of centroid coordinates
        """
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
            return (cx, cy)
        
        # Fallback to mean of vertices
        vertices = contour.reshape(-1, 2)
        return (np.mean(vertices[:, 0]), np.mean(vertices[:, 1]))
    
    def perimeter(self, contour):
        """
        Calculate perimeter of contour.
        
        Args:
            contour: OpenCV contour
            
        Returns:
            Perimeter in pixels
        """
        return cv2.arcLength(contour, True)
    
    def perimeter_cm(self, contour):
        """
        Calculate perimeter in cm.
        
        Args:
            contour: OpenCV contour
            
        Returns:
            Perimeter in cm
        """
        return cv2.arcLength(contour, True) / self.pixels_per_cm
    
    def bounding_dimensions_cm(self, contour):
        """
        Get bounding box dimensions in cm.
        
        Args:
            contour: OpenCV contour
            
        Returns:
            Tuple (width_cm, height_cm)
        """
        x, y, w, h = cv2.boundingRect(contour)
        return (w / self.pixels_per_cm, h / self.pixels_per_cm)


# =============================================================================
# VALIDATION AND TESTING
# =============================================================================

def test_known_shapes():
    """
    Test area calculation with known geometric shapes.
    """
    calc = AreaCalculator(pixels_per_cm=10)
    
    print("\n" + "="*50)
    print("AREA CALCULATOR - Validation Tests")
    print("="*50 + "\n")
    
    # Test 1: Square (100x100 pixels = 10x10 cm = 100 cm²)
    square = np.array([
        [0, 0], [100, 0], [100, 100], [0, 100]
    ], dtype=np.int32).reshape(-1, 1, 2)
    
    area_px = calc.contour_area_px(square)
    area_cm2 = calc.contour_area_cm2(square)
    
    print("Test 1: Square 100x100 pixels (10x10 cm)")
    print(f"  Expected: 10000 px² = 100 cm²")
    print(f"  Got:      {area_px:.1f} px² = {area_cm2:.2f} cm²")
    print(f"  Status:   {'PASS ✓' if abs(area_cm2 - 100) < 0.1 else 'FAIL ✗'}")
    
    # Test 2: Rectangle (200x50 pixels = 20x5 cm = 100 cm²)
    rectangle = np.array([
        [0, 0], [200, 0], [200, 50], [0, 50]
    ], dtype=np.int32).reshape(-1, 1, 2)
    
    area_px = calc.contour_area_px(rectangle)
    area_cm2 = calc.contour_area_cm2(rectangle)
    
    print("\nTest 2: Rectangle 200x50 pixels (20x5 cm)")
    print(f"  Expected: 10000 px² = 100 cm²")
    print(f"  Got:      {area_px:.1f} px² = {area_cm2:.2f} cm²")
    print(f"  Status:   {'PASS ✓' if abs(area_cm2 - 100) < 0.1 else 'FAIL ✗'}")
    
    # Test 3: Triangle (base=100, height=100 pixels = area = 5000 px² = 50 cm²)
    triangle = np.array([
        [50, 0], [100, 100], [0, 100]
    ], dtype=np.int32).reshape(-1, 1, 2)
    
    area_px = calc.contour_area_px(triangle)
    area_cm2 = calc.contour_area_cm2(triangle)
    
    print("\nTest 3: Triangle base=100, height=100 pixels")
    print(f"  Expected: 5000 px² = 50 cm²")
    print(f"  Got:      {area_px:.1f} px² = {area_cm2:.2f} cm²")
    print(f"  Status:   {'PASS ✓' if abs(area_cm2 - 50) < 0.1 else 'FAIL ✗'}")
    
    # Test 4: Circle approximation (radius=50 pixels = 5 cm, area ≈ 78.54 cm²)
    n_points = 100
    radius = 50
    angles = np.linspace(0, 2*np.pi, n_points, endpoint=False)
    circle_points = np.array([
        [int(radius + radius * np.cos(a)), int(radius + radius * np.sin(a))]
        for a in angles
    ], dtype=np.int32).reshape(-1, 1, 2)
    
    area_px = calc.contour_area_px(circle_points)
    area_cm2 = calc.contour_area_cm2(circle_points)
    expected = np.pi * (radius/10)**2  # π r² with r in cm
    
    print(f"\nTest 4: Circle radius=50 pixels (5 cm)")
    print(f"  Expected: ~{np.pi * radius**2:.0f} px² = ~{expected:.2f} cm²")
    print(f"  Got:      {area_px:.1f} px² = {area_cm2:.2f} cm²")
    error = abs(area_cm2 - expected) / expected * 100
    print(f"  Error:    {error:.1f}%")
    print(f"  Status:   {'PASS ✓' if error < 5 else 'FAIL ✗'}")
    
    # Test 5: Compare with OpenCV's implementation
    print("\nTest 5: Comparison with OpenCV's contourArea")
    
    shapes = [
        ("Square", square),
        ("Rectangle", rectangle),
        ("Triangle", triangle),
        ("Circle", circle_points)
    ]
    
    all_match = True
    for name, shape in shapes:
        green_area = calc.contour_area_px(shape)
        cv_area = calc.contour_area_cv(shape)
        match = abs(green_area - cv_area) < 0.5
        if not match:
            all_match = False
        print(f"  {name}: Green={green_area:.1f}, OpenCV={cv_area:.1f} "
              f"{'✓' if match else '✗'}")
    
    print(f"\n  Overall: {'PASS ✓' if all_match else 'FAIL ✗'}")
    print("="*50 + "\n")


if __name__ == "__main__":
    test_known_shapes()
