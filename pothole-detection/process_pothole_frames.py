"""
Batch Processing Script for Pothole Frames
==========================================

Processes all frames in pothole-frames/ directory and outputs
cleaned, restored frames ready for Sprint 3 segmentation.

Usage:
    python process_pothole_frames.py
    python process_pothole_frames.py --aggressive  # More aggressive shadow removal
    python process_pothole_frames.py --compare     # Generate before/after comparisons
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path

# Import restoration engine
from restoration_engine import (
    RestorationEngine, 
    compute_quality_metrics, 
    create_comparison_image
)


def process_frames(input_dir='pothole-frames', 
                   output_dir='pothole-frames-restored',
                   aggressive=False,
                   generate_comparisons=True):
    """
    Process all pothole frames with restoration engine.
    
    Args:
        input_dir: Directory containing original IPM frames
        output_dir: Directory for restored frames
        aggressive: Use aggressive settings for heavily degraded images
        generate_comparisons: Generate side-by-side comparison images
        
    Returns:
        Dictionary with processing statistics
    """
    # Configuration based on mode
    if aggressive:
        config = {
            'blur_threshold': 80,
            'shadow_strength': 0.85,
            'deblur_strength': 0.7,
            'retinex_scales': [10, 60, 200]
        }
    else:
        config = {
            'blur_threshold': 100,
            'shadow_strength': 0.7,
            'deblur_strength': 0.5,
            'retinex_scales': [15, 80, 250]
        }
    
    # Initialize engine
    engine = RestorationEngine(config)
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    comparison_dir = 'restoration_results'
    if generate_comparisons:
        os.makedirs(comparison_dir, exist_ok=True)
    
    # Get input files
    input_path = Path(input_dir)
    image_files = sorted([
        f for f in input_path.glob('*') 
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
    ])
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return None
    
    print("\n" + "="*70)
    print("POTHOLE FRAME RESTORATION - Sprint 2")
    print("="*70)
    print(f"\nInput directory:  {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Mode: {'Aggressive' if aggressive else 'Standard'}")
    print(f"Found {len(image_files)} images to process")
    print("-"*70)
    
    # Statistics
    stats = {
        'total': len(image_files),
        'processed': 0,
        'failed': 0,
        'avg_sharpness_improvement': 0,
        'metrics': []
    }
    
    # Process each frame
    for img_path in image_files:
        filename = img_path.name
        
        # Read image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  [FAIL] {filename} - Could not read image")
            stats['failed'] += 1
            continue
        
        # Apply restoration
        try:
            restored = engine.restore(image, apply_stabilization=False)
        except Exception as e:
            print(f"  [FAIL] {filename} - {str(e)}")
            stats['failed'] += 1
            continue
        
        # Save restored image
        output_path = os.path.join(output_dir, filename)
        cv2.imwrite(output_path, restored)
        
        # Compute metrics
        metrics = compute_quality_metrics(image, restored)
        stats['metrics'].append(metrics)
        
        # Print progress
        sharpness_change = metrics['sharpness_improvement']
        sign = "+" if sharpness_change >= 0 else ""
        print(f"  [OK] {filename:15} | Sharpness: {metrics['original_sharpness']:7.1f} → "
              f"{metrics['restored_sharpness']:7.1f} ({sign}{sharpness_change:.1f})")
        
        # Generate comparison
        if generate_comparisons:
            comparison = create_comparison_image(image, restored, metrics)
            comp_path = os.path.join(comparison_dir, f'compare_{filename}')
            cv2.imwrite(comp_path, comparison)
        
        stats['processed'] += 1
    
    # Calculate averages
    if stats['metrics']:
        avg_improvement = np.mean([m['sharpness_improvement'] for m in stats['metrics']])
        stats['avg_sharpness_improvement'] = avg_improvement
    
    # Print summary
    print("-"*70)
    print("\nSUMMARY")
    print(f"  Processed: {stats['processed']}/{stats['total']}")
    print(f"  Failed:    {stats['failed']}")
    print(f"  Avg sharpness improvement: {stats['avg_sharpness_improvement']:+.1f}")
    
    if generate_comparisons:
        print(f"\nComparison images saved to: {comparison_dir}/")
    
    print(f"Restored images saved to: {output_dir}/")
    print("="*70 + "\n")
    
    return stats


def create_summary_grid(input_dir='pothole-frames', 
                        output_dir='pothole-frames-restored',
                        grid_output='restoration_results/summary_grid.jpg'):
    """
    Create a grid showing all before/after pairs.
    
    Args:
        input_dir: Directory with original frames
        output_dir: Directory with restored frames
        grid_output: Path to save the grid image
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    image_files = sorted([
        f for f in input_path.glob('*.jpg')
    ])[:12]  # Limit to 12 for grid
    
    if len(image_files) < 2:
        print("Not enough images for grid")
        return
    
    # Determine grid size (2 columns: original | restored)
    n_images = len(image_files)
    rows = (n_images + 2) // 3  # 3 pairs per row
    
    # Load first image to get dimensions
    sample = cv2.imread(str(image_files[0]))
    h, w = sample.shape[:2]
    
    # Create thumbnail size
    thumb_w, thumb_h = 200, 150
    
    # Create grid
    grid_w = thumb_w * 6 + 50  # 3 pairs with gaps
    grid_h = thumb_h * rows + 50 * rows
    grid = np.ones((grid_h, grid_w, 3), dtype=np.uint8) * 240
    
    # Add images
    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, img_path in enumerate(image_files):
        row = idx // 3
        col = idx % 3
        
        # Positions
        x_orig = col * (thumb_w * 2 + 20) + 10
        x_rest = x_orig + thumb_w + 5
        y = row * (thumb_h + 50) + 40
        
        # Load and resize
        original = cv2.imread(str(img_path))
        restored_path = output_path / img_path.name
        if restored_path.exists():
            restored = cv2.imread(str(restored_path))
        else:
            restored = original.copy()
        
        orig_thumb = cv2.resize(original, (thumb_w, thumb_h))
        rest_thumb = cv2.resize(restored, (thumb_w, thumb_h))
        
        # Place on grid
        grid[y:y+thumb_h, x_orig:x_orig+thumb_w] = orig_thumb
        grid[y:y+thumb_h, x_rest:x_rest+thumb_w] = rest_thumb
        
        # Label
        cv2.putText(grid, img_path.stem, (x_orig, y - 10), 
                    font, 0.4, (0, 0, 0), 1)
    
    # Add header
    cv2.putText(grid, "Original → Restored", (grid_w // 2 - 100, 25),
                font, 0.7, (0, 0, 0), 2)
    
    # Save
    os.makedirs(os.path.dirname(grid_output), exist_ok=True)
    cv2.imwrite(grid_output, grid)
    print(f"Summary grid saved to: {grid_output}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Process pothole frames with restoration engine"
    )
    parser.add_argument('--input', '-i', type=str, default='pothole-frames',
                        help='Input directory (default: pothole-frames)')
    parser.add_argument('--output', '-o', type=str, default='pothole-frames-restored',
                        help='Output directory (default: pothole-frames-restored)')
    parser.add_argument('--aggressive', '-a', action='store_true',
                        help='Use aggressive restoration settings')
    parser.add_argument('--no-compare', action='store_true',
                        help='Skip generating comparison images')
    parser.add_argument('--grid', action='store_true',
                        help='Generate summary grid after processing')
    
    args = parser.parse_args()
    
    # Process frames
    stats = process_frames(
        input_dir=args.input,
        output_dir=args.output,
        aggressive=args.aggressive,
        generate_comparisons=not args.no_compare
    )
    
    # Generate grid if requested
    if args.grid and stats and stats['processed'] > 0:
        create_summary_grid(args.input, args.output)
