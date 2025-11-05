#!/usr/bin/env python3
"""
PCB-Vision-Inspector: Utility Functions
"""

import cv2
import numpy as np
import yaml
from pathlib import Path
from typing import Tuple, Dict, List, Optional


def load_config(config_path: str) -> Dict:
    """Load YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def yolo_to_bbox(coords: Tuple[float, float, float, float], w: int, h: int) -> Tuple[int, int, int, int]:
    """Convert YOLO format to bbox (x1, y1, x2, y2)."""
    cx, cy, bw, bh = coords
    x1 = int((cx - bw / 2) * w)
    y1 = int((cy - bh / 2) * h)
    x2 = int((cx + bw / 2) * w)
    y2 = int((cy + bh / 2) * h)
    return (x1, y1, x2, y2)


def bbox_to_yolo(bbox: Tuple[int, int, int, int], w: int, h: int) -> Tuple[float, float, float, float]:
    """Convert bbox to YOLO format."""
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2) / w
    cy = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return (cx, cy, bw, bh)


def calculate_iou(bbox1: Tuple, bbox2: Tuple) -> float:
    """Calculate IoU between two boxes."""
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union = area1 + area2 - inter
    
    return inter / union if union > 0 else 0


def visualize_annotations(image_path: str, label_path: str, class_names: List[str]) -> np.ndarray:
    """Visualize YOLO annotations on image."""
    image = cv2.imread(str(image_path))
    h, w = image.shape[:2]
    
    colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
    
    if Path(label_path).exists():
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1, y1, x2, y2 = yolo_to_bbox((cx, cy, bw, bh), w, h)
                    
                    color = colors[class_id % len(colors)]
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(image, class_names[class_id], (x1, y1 - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return image


def analyze_dataset(data_yaml_path: str) -> Dict:
    """Analyze YOLO dataset statistics."""
    config = load_config(data_yaml_path)
    base = Path(data_yaml_path).parent
    
    stats = {'nc': config['nc'], 'names': config['names'], 'splits': {}}
    
    for split, path_key in [('train', 'train'), ('val', 'val')]:
        if path_key in config:
            split_path = base / config[path_key]
            labels_path = Path(str(split_path).replace('images', 'labels'))
            
            if labels_path.exists():
                class_counts = {i: 0 for i in range(config['nc'])}
                total = 0
                n_images = 0
                
                for lf in labels_path.glob('*.txt'):
                    n_images += 1
                    with open(lf) as f:
                        for line in f:
                            parts = line.strip().split()
                            if parts:
                                class_id = int(parts[0])
                                if class_id < config['nc']:
                                    class_counts[class_id] += 1
                                total += 1
                
                stats['splits'][split] = {
                    'images': n_images,
                    'objects': total,
                    'distribution': class_counts
                }
    
    return stats
