"""
Pothole Detection Pipeline - Sprint 3 Final Deliverable
========================================================

End-to-end pipeline that processes video frames and generates
a CSV report with pothole measurements.

Output format: [Frame_ID, Pothole_ID, Area_cm2, Center_X, Center_Y]

Usage:
    python pothole_pipeline.py --input pothole-frames-restored/ --output report.csv
    
Or for full video processing:
    python pothole_pipeline.py --video road_video.mp4 --output report.csv
"""

import cv2
import numpy as np
import os
import csv
import argparse
from pathlib import Path
from datetime import datetime

from segmentation_engine import SegmentationEngine, draw_potholes
from area_calculator import AreaCalculator


class PotholePipeline:
    """
    End-to-end pothole detection and measurement pipeline.
    
    Integrates:
    - Segmentation Engine (Sprint 3)
    - Area Calculator (Sprint 3) 
    - Restoration Engine (Sprint 2) - optional
    - IPM (Sprint 1) - optional
    """
    
    def __init__(self, config=None):
        """
        Initialize pipeline.
        
        Args:
            config: Dictionary with optional settings:
                - pixels_per_cm: Scale factor (default: 10)
                - min_area_cm2: Minimum pothole area in cm² (default: 5)
                - max_area_cm2: Maximum pothole area in cm² (default: 5000)
                - save_visualizations: Whether to save annotated images
        """
        self.config = config or {}
        
        # Scale factor
        self.pixels_per_cm = self.config.get('pixels_per_cm', 10)
        
        # Area thresholds in cm²
        self.min_area_cm2 = self.config.get('min_area_cm2', 4)
        self.max_area_cm2 = self.config.get('max_area_cm2', 20000)
        
        # Convert to pixels for segmentation engine
        min_area_px = self.min_area_cm2 * (self.pixels_per_cm ** 2)
        max_area_px = self.max_area_cm2 * (self.pixels_per_cm ** 2)
        
        # Initialize components
        self.debug = self.config.get('debug', False)
        engine_config = {
            'min_area_px': min_area_px,
            'max_area_px': max_area_px,
            'debug': self.debug
        }
        self.segmentation = SegmentationEngine(config=engine_config)
        
        self.area_calc = AreaCalculator(pixels_per_cm=self.pixels_per_cm)
        
        self.save_viz = self.config.get('save_visualizations', True)

    def process_video(self, video_path, output_csv, viz_dir=None):
        """
        Process a video file frame by frame.
        
        Args:
            video_path: Path to video file
            output_csv: Path to output CSV file
            viz_dir: Optional directory for visualizations
            
        Returns:
            List of all pothole records
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return []

        # Create visualization directory
        if self.save_viz and viz_dir:
            os.makedirs(viz_dir, exist_ok=True)
        
        all_records = []
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"\nProcessing video: {video_path} ({frame_count} frames)")
        print("-" * 60)
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_id = f"frame_{frame_idx:04d}"
            
            # Process frame
            records = self.process_frame(frame, frame_id)
            all_records.extend(records)
            
            # Print progress every 10 frames or if pothole found
            if records or frame_idx % 10 == 0:
                if records:
                    areas = [r['area_cm2'] for r in records]
                    print(f"  [OK] Frame {frame_idx}: {len(records)} pothole(s), "
                          f"areas: {', '.join(f'{a:.1f}cm²' for a in areas)}")
                else:
                    if frame_idx % 50 == 0:
                        print(f"  Processing frame {frame_idx}/{frame_count}...")
            
            # Save visualization
            if self.save_viz and viz_dir:
                # Create pothole list for visualization
                potholes_viz = [{
                    'id': r['pothole_id'],
                    'contour': r['contour'],
                    'area_px': r['area_px'],
                    'centroid': (r['center_x'], r['center_y'])
                } for r in records if r['frame_id'] == frame_id]
                
                annotated = self._draw_annotated(frame, potholes_viz)
                viz_path = os.path.join(viz_dir, f'annotated_{frame_id}.jpg')
                cv2.imwrite(viz_path, annotated)
            
            frame_idx += 1
            
        cap.release()
        
        # Write CSV
        self._write_csv(output_csv, all_records)
        
        print("-" * 60)
        print(f"Total potholes detected: {len(all_records)}")
        print(f"Report saved to: {output_csv}")
        if self.save_viz and viz_dir:
            print(f"Visualizations saved to: {viz_dir}")
        
        return all_records
    
    def process_frame(self, image, frame_id):
        """
        Process a single frame and extract pothole measurements.
        
        Args:
            image: BGR image (already restored)
            frame_id: Identifier for this frame
            
        Returns:
            List of pothole records:
            [{'frame_id', 'pothole_id', 'area_cm2', 'center_x', 'center_y'}, ...]
        """
        # Detect potholes
        potholes = self.segmentation.detect_potholes(image)
        
        # Convert to output format with cm² measurements
        records = []
        for pothole in potholes:
            contour = pothole['contour']
            
            # Calculate area using Green's theorem
            area_cm2 = self.area_calc.contour_area_cm2(contour)
            
            # Get centroid
            cx, cy = pothole['centroid']
            
            records.append({
                'frame_id': frame_id,
                'pothole_id': pothole['id'],
                'area_cm2': round(area_cm2, 2),
                'center_x': round(cx, 1),
                'center_y': round(cy, 1),
                'area_px': pothole['area_px'],  # Keep for reference
                'contour': contour  # Keep for visualization
            })
        
        return records
    
    def process_directory(self, input_dir, output_csv, viz_dir=None):
        """
        Process all frames in a directory.
        
        Args:
            input_dir: Directory containing restored frames
            output_csv: Path to output CSV file
            viz_dir: Optional directory for visualizations
            
        Returns:
            List of all pothole records
        """
        image_files = []
        if os.path.isfile(input_dir):
             # Handle single file input
             path = Path(input_dir)
             if path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                 image_files = [path]
             else:
                 print(f"Error: Unsupported file type: {input_dir}")
                 return []
        else:
            # Handle directory input
            input_path = Path(input_dir)
            if not input_path.exists():
                print(f"Error: Input directory not found: {input_dir}")
                return []
                
            image_files = sorted(input_path.glob('*.jpg')) + \
                          sorted(input_path.glob('*.png')) + \
                          sorted(input_path.glob('*.jpeg'))
        
        if not image_files:
            print(f"No images found in {input_dir}")
            return []
        
        # Create visualization directory
        if self.save_viz and viz_dir:
            os.makedirs(viz_dir, exist_ok=True)
        
        all_records = []
        
        print(f"\nProcessing {len(image_files)} frames...")
        print("-" * 60)
        
        for img_path in image_files:
            # Extract frame ID from filename
            frame_id = img_path.stem  # e.g., "1" from "1.jpg"
            
            # Load image
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"  [SKIP] {img_path.name} - Could not read")
                continue
            
            # Process frame
            records = self.process_frame(image, frame_id)
            all_records.extend(records)
            
            # Print progress
            if records:
                areas = [r['area_cm2'] for r in records]
                print(f"  [OK] {img_path.name}: {len(records)} pothole(s), "
                      f"areas: {', '.join(f'{a:.1f}cm²' for a in areas)}")
            else:
                print(f"  [OK] {img_path.name}: No potholes detected")
            
            # Save visualization
            if self.save_viz and viz_dir:
                # Create pothole list for visualization
                potholes_viz = [{
                    'id': r['pothole_id'],
                    'contour': r['contour'],
                    'area_px': r['area_px'],
                    'centroid': (r['center_x'], r['center_y'])
                } for r in records if r['frame_id'] == frame_id]
                
                annotated = self._draw_annotated(image, potholes_viz)
                viz_path = os.path.join(viz_dir, f'annotated_{img_path.name}')
                cv2.imwrite(viz_path, annotated)
        
        # Write CSV
        self._write_csv(output_csv, all_records)
        
        print("-" * 60)
        print(f"Total potholes detected: {len(all_records)}")
        print(f"Report saved to: {output_csv}")
        if self.save_viz and viz_dir:
            print(f"Visualizations saved to: {viz_dir}")
        
        return all_records
    
    def _draw_annotated(self, image, potholes):
        """
        Draw annotated image with pothole IDs and areas in cm².
        """
        annotated = image.copy()
        
        for p in potholes:
            contour = p['contour']
            cx, cy = p['centroid']
            pid = p['id']
            area_px = p['area_px']
            area_cm2 = area_px * self.area_calc.px2_to_cm2
            
            # Draw contour
            cv2.drawContours(annotated, [contour], -1, (0, 255, 0), 2)
            
            # Draw centroid
            cv2.circle(annotated, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            
            # Draw ID and area
            cv2.putText(
                annotated, f"#{pid}: {area_cm2:.1f}cm²",
                (int(cx) + 10, int(cy)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
            )
        
        return annotated
    
    def _write_csv(self, output_path, records):
        """
        Write records to CSV file.
        
        Format: Frame_ID, Pothole_ID, Area_cm2, Center_X, Center_Y
        """
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow(['Frame_ID', 'Pothole_ID', 'Area_cm2', 
                           'Center_X', 'Center_Y'])
            
            # Data rows
            for record in records:
                writer.writerow([
                    record['frame_id'],
                    record['pothole_id'],
                    record['area_cm2'],
                    record['center_x'],
                    record['center_y']
                ])
    
    def generate_summary(self, records):
        """
        Generate summary statistics from records.
        
        Args:
            records: List of pothole records
            
        Returns:
            Dictionary with summary statistics
        """
        if not records:
            return {
                'total_potholes': 0,
                'total_frames_with_potholes': 0,
                'total_area_cm2': 0,
                'avg_area_cm2': 0,
                'min_area_cm2': 0,
                'max_area_cm2': 0
            }
        
        areas = [r['area_cm2'] for r in records]
        frames_with_potholes = len(set(r['frame_id'] for r in records))
        
        return {
            'total_potholes': len(records),
            'total_frames_with_potholes': frames_with_potholes,
            'total_area_cm2': round(sum(areas), 2),
            'avg_area_cm2': round(np.mean(areas), 2),
            'min_area_cm2': round(min(areas), 2),
            'max_area_cm2': round(max(areas), 2)
        }


# =============================================================================
# MAIN - CLI Interface
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Pothole Detection Pipeline - Sprint 3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Process restored frames:
    python pothole_pipeline.py --input pothole-frames-restored/ --output report.csv
    
  With custom scale:
    python pothole_pipeline.py --input frames/ --output report.csv --scale 15
    
  Without visualizations:
    python pothole_pipeline.py --input frames/ --output report.csv --no-viz
"""
    )
    
    parser.add_argument('--input', '-i', type=str,
                        default='pothole-frames-restored',
                        help='Input directory with restored frames OR video file')
    parser.add_argument('--video', type=str,
                        help='Input video file (alternative to --input)')
    parser.add_argument('--output', '-o', type=str,
                        default='pothole_report.csv',
                        help='Output CSV file path')
    parser.add_argument('--viz-dir', '-v', type=str,
                        default='segmentation_results',
                        help='Directory for visualization outputs')
    parser.add_argument('--scale', '-s', type=float,
                        default=10.0,
                        help='Pixels per cm (default: 10)')
    parser.add_argument('--min-area', type=float,
                        default=4.0,
                        help='Minimum pothole area in cm² (default: 4)')
    parser.add_argument('--max-area', type=float,
                        default=20000.0,
                        help='Maximum pothole area in cm² (default: 20000)')
    parser.add_argument('--no-viz', action='store_true',
                        help='Skip visualization generation')
    
    args = parser.parse_args()
    
    # Print header
    print("\n" + "="*60)
    print("POTHOLE DETECTION PIPELINE - Sprint 3 Final Deliverable")
    print("="*60)
    print("POTHOLE DETECTION PIPELINE - Sprint 3 Final Deliverable")
    print("="*60)
    input_source = args.video if args.video else args.input
    print(f"\nInput:  {input_source}")
    print(f"Output: {args.output}")
    print(f"Scale:  {args.scale} pixels/cm")
    print(f"Min area: {args.min_area} cm²")
    print(f"Max area: {args.max_area} cm²")
    
    # Initialize pipeline
    config = {
        'pixels_per_cm': args.scale,
        'min_area_cm2': args.min_area,
        'max_area_cm2': args.max_area,
        'save_visualizations': not args.no_viz
    }
    
    pipeline = PotholePipeline(config)
    
    # Process frames
    viz_dir = args.viz_dir if not args.no_viz else None
    
    if args.video:
        records = pipeline.process_video(args.video, args.output, viz_dir)
    elif os.path.isfile(args.input) and args.input.lower().endswith(('.mp4', '.avi', '.mov')):
         # Allow passing video file to --input
        records = pipeline.process_video(args.input, args.output, viz_dir)
    else:
        records = pipeline.process_directory(args.input, args.output, viz_dir)
    
    # Print summary
    summary = pipeline.generate_summary(records)
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"  Total potholes detected:     {summary['total_potholes']}")
    print(f"  Frames with potholes:        {summary['total_frames_with_potholes']}")
    print(f"  Total damaged area:          {summary['total_area_cm2']} cm²")
    print(f"  Average pothole size:        {summary['avg_area_cm2']} cm²")
    print(f"  Smallest pothole:            {summary['min_area_cm2']} cm²")
    print(f"  Largest pothole:             {summary['max_area_cm2']} cm²")
    print("="*60 + "\n")
    
    return records


if __name__ == "__main__":
    main()
