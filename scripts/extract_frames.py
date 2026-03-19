#!/usr/bin/env python3
"""
Script extract frames từ video.

Sử dụng cho FaceForensics++ dataset.

Usage:
    python scripts/extract_frames.py \\
        --video_dir data/raw \\
        --output_dir data/processed/frames \\
        --num_frames 30

Author: [Tên sinh viên]
Date: Tháng 3/2026
"""

import os
import argparse
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np


def extract_frames_from_video(video_path: str, 
                               output_dir: str, 
                               num_frames: int = 30,
                               method: str = 'uniform') -> bool:
    """
    Extract frames từ một video.
    
    Args:
        video_path: Path đến video file
        output_dir: Thư mục output
        num_frames: Số frames cần extract
        method: 'uniform' (đều) hoặc 'random'
    
    Returns:
        True nếu thành công
    """
    # Mở video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return False
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        print(f"Error: Empty video {video_path}")
        return False
    
    # Tính frame indices cần extract
    if method == 'uniform':
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    else:  # random
        indices = np.sort(np.random.choice(total_frames, num_frames, replace=False))
    
    # Tạo thư mục output
    video_name = Path(video_path).stem
    output_path = Path(output_dir) / video_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Extract frames
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        if frame_count in indices:
            # Lưu frame
            output_file = output_path / f"frame_{saved_count:04d}.jpg"
            cv2.imwrite(str(output_file), frame)
            saved_count += 1
        
        frame_count += 1
        
        if saved_count >= num_frames:
            break
    
    cap.release()
    
    return saved_count == num_frames


def main():
    parser = argparse.ArgumentParser(description='Extract frames from videos')
    parser.add_argument('--video_dir', type=str, required=True,
                       help='Directory containing videos')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for frames')
    parser.add_argument('--num_frames', type=int, default=30,
                       help='Number of frames to extract per video')
    parser.add_argument('--method', type=str, default='uniform',
                       choices=['uniform', 'random'],
                       help='Frame selection method')
    parser.add_argument('--ext', type=str, default='mp4',
                       help='Video file extension')
    
    args = parser.parse_args()
    
    # Tìm tất cả videos
    video_paths = list(Path(args.video_dir).rglob(f'*.{args.ext}'))
    
    print(f"Found {len(video_paths)} videos")
    print(f"Extracting {args.num_frames} frames per video...")
    
    # Extract frames
    success_count = 0
    
    for video_path in tqdm(video_paths, desc="Processing videos"):
        success = extract_frames_from_video(
            str(video_path),
            args.output_dir,
            args.num_frames,
            args.method
        )
        
        if success:
            success_count += 1
    
    print(f"\nSuccessfully processed: {success_count}/{len(video_paths)} videos")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
