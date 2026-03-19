#!/usr/bin/env python3
"""
Script crop faces từ ảnh sử dụng InsightFace.

Usage:
    python scripts/crop_faces.py \\
        --input_dir data/processed/frames \\
        --output_dir dataset \\
        --size 256

Author: [Tên sinh viên]
Date: Tháng 3/2026
"""

import os
import argparse
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np

# InsightFace
try:
    import insightface
    from insightface.app import FaceAnalysis
except ImportError:
    print("Warning: insightface not installed. Run: pip install insightface")
    insightface = None


def crop_face_from_image(image_path: str, 
                         app,
                         output_size: int = 256) -> np.ndarray:
    """
    Crop face từ một ảnh.
    
    Args:
        image_path: Path đến ảnh
        app: FaceAnalysis instance
        output_size: Kích thước output
    
    Returns:
        Cropped face image hoặc None nếu không detect được
    """
    # Đọc ảnh
    img = cv2.imread(image_path)
    
    if img is None:
        return None
    
    # Detect faces
    faces = app.get(img)
    
    if len(faces) == 0:
        return None
    
    # Lấy face lớn nhất
    largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    
    # Get bounding box
    bbox = largest_face.bbox.astype(int)
    x1, y1, x2, y2 = bbox
    
    # Add margin (20%)
    h, w = img.shape[:2]
    margin = 0.2
    
    width = x2 - x1
    height = y2 - y1
    
    x1 = max(0, int(x1 - margin * width))
    y1 = max(0, int(y1 - margin * height))
    x2 = min(w, int(x2 + margin * width))
    y2 = min(h, int(y2 + margin * height))
    
    # Crop
    face_img = img[y1:y2, x1:x2]
    
    # Resize về output_size
    face_img = cv2.resize(face_img, (output_size, output_size))
    
    return face_img


def main():
    parser = argparse.ArgumentParser(description='Crop faces from images')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input directory with images')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for cropped faces')
    parser.add_argument('--size', type=int, default=256,
                       help='Output face size')
    parser.add_argument('--model', type=str, default='buffalo_l',
                       choices=['buffalo_l', 'buffalo_m', 'buffalo_s'],
                       help='InsightFace model')
    
    args = parser.parse_args()
    
    if insightface is None:
        print("Error: insightface not installed")
        return
    
    # Initialize FaceAnalysis
    print("Loading InsightFace model...")
    app = FaceAnalysis(name=args.model, root='./models')
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("Model loaded!")
    
    # Tìm tất cả ảnh
    image_paths = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_paths.extend(Path(args.input_dir).rglob(ext))
    
    print(f"Found {len(image_paths)} images")
    
    # Process
    success_count = 0
    fail_count = 0
    
    for img_path in tqdm(image_paths, desc="Cropping faces"):
        # Tạo output path giữ cấu trúc thư mục
        rel_path = img_path.relative_to(args.input_dir)
        output_path = Path(args.output_dir) / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Crop face
        face_img = crop_face_from_image(str(img_path), app, args.size)
        
        if face_img is not None:
            cv2.imwrite(str(output_path), face_img)
            success_count += 1
        else:
            fail_count += 1
            print(f"Warning: No face detected in {img_path}")
    
    print(f"\nSuccessfully cropped: {success_count}/{len(image_paths)}")
    print(f"Failed (no face): {fail_count}/{len(image_paths)}")
    print(f"Success rate: {success_count/len(image_paths)*100:.1f}%")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
