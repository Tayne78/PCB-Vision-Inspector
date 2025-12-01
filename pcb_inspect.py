#!/usr/bin/env python3
"""
PCB-Vision-Inspector: Inspection Module
========================================
Real-time PCB defect detection with PASS/FAIL overlay.

Author: Thomas K.
Date: December 2025
License: MIT
"""

import argparse
import cv2
import numpy as np
import time
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum

from ultralytics import YOLO


class InspectionStatus(Enum):
    PASS = "PASS"
    FAIL = "FAIL"


@dataclass
class DetectionResult:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]


@dataclass  
class InspectionResult:
    status: InspectionStatus
    defect_count: int
    detections: List[DetectionResult]
    inference_time_ms: float


class PCBInspector:
    """
    Real-time PCB inspection with YOLOv5.
    Provides PASS/FAIL status overlay for quality control.
    """
    
    COLORS = {
        'pass': (0, 200, 0),
        'fail': (0, 0, 255),
        'info': (255, 200, 0),
        'white': (255, 255, 255),
        'black': (0, 0, 0),
    }
    
    DEFECT_COLORS = {
        0: (255, 100, 100),   # missing_hole
        1: (100, 255, 100),   # mouse_bite  
        2: (100, 100, 255),   # short
    }
    
    CLASS_NAMES = {
        0: 'Missing Hole',
        1: 'Mouse Bite',
        2: 'Short Circuit'
    }
    
    def __init__(
        self,
        weights_path: str,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        device: Optional[str] = None
    ):
        self.weights_path = Path(weights_path)
        self.conf_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {self.weights_path}")
        
        print(f"[INFO] Loading model: {self.weights_path}")
        self.model = YOLO(str(self.weights_path))
        
        import torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[INFO] Device: {self.device}, Conf: {self.conf_threshold}")
    
    def detect(self, image: np.ndarray) -> InspectionResult:
        """Run detection on image."""
        start_time = time.time()
        
        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )[0]
        
        inference_time = (time.time() - start_time) * 1000
        
        detections = []
        if results.boxes is not None:
            for box in results.boxes:
                class_id = int(box.cls[0])
                detection = DetectionResult(
                    class_id=class_id,
                    class_name=self.CLASS_NAMES.get(class_id, f"Class_{class_id}"),
                    confidence=float(box.conf[0]),
                    bbox=tuple(map(int, box.xyxy[0]))
                )
                detections.append(detection)
        
        status = InspectionStatus.FAIL if detections else InspectionStatus.PASS
        
        return InspectionResult(
            status=status,
            defect_count=len(detections),
            detections=detections,
            inference_time_ms=inference_time
        )
    
    def draw_overlay(self, image: np.ndarray, result: InspectionResult) -> np.ndarray:
        """Draw PASS/FAIL overlay and bounding boxes."""
        output = image.copy()
        
        # Draw bounding boxes
        for det in result.detections:
            x1, y1, x2, y2 = det.bbox
            color = self.DEFECT_COLORS.get(det.class_id, (0, 0, 255))
            
            # Semi-transparent fill
            overlay = output.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, 0.3, output, 0.7, 0, output)
            
            # Border
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Label
            label = f"{det.class_name}: {det.confidence:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(output, (x1, y1 - lh - 10), (x1 + lw + 5, y1), color, -1)
            cv2.putText(output, label, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS['white'], 1, cv2.LINE_AA)
        
        # Draw status panel
        self._draw_status_panel(output, result)
        
        return output
    
    def _draw_status_panel(self, image: np.ndarray, result: InspectionResult):
        """Draw status overlay panel."""
        panel_h, panel_w = 100, 280
        px, py = 10, 10
        
        # Panel background
        overlay = image.copy()
        cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), self.COLORS['black'], -1)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        
        # Border color based on status
        status_color = self.COLORS['pass'] if result.status == InspectionStatus.PASS else self.COLORS['fail']
        cv2.rectangle(image, (px, py), (px + panel_w, py + panel_h), status_color, 3)
        
        # Status text
        cv2.putText(image, f"STATUS: {result.status.value}",
                    (px + 15, py + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2, cv2.LINE_AA)
        
        # Defect count
        cv2.putText(image, f"Defects found: {result.defect_count}",
                    (px + 15, py + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.COLORS['white'], 1, cv2.LINE_AA)
        
        # Inference time
        cv2.putText(image, f"Inference: {result.inference_time_ms:.1f} ms",
                    (px + 15, py + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COLORS['info'], 1, cv2.LINE_AA)
        
        # Status indicator
        cv2.circle(image, (px + panel_w - 25, py + 30), 15, status_color, -1)
        cv2.circle(image, (px + panel_w - 25, py + 30), 15, self.COLORS['white'], 2)
    
    def inspect_image(self, image_path: str, output_path: Optional[str] = None, show: bool = True):
        """Inspect a static image."""
        print(f"\n[INSPECT] Image: {image_path}")
        
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load: {image_path}")
        
        result = self.detect(image)
        output = self.draw_overlay(image, result)
        
        # Print results
        icon = "✓" if result.status == InspectionStatus.PASS else "✗"
        print(f"[{icon}] STATUS: {result.status.value}")
        print(f"    Defects: {result.defect_count}")
        for det in result.detections:
            print(f"    - {det.class_name} ({det.confidence:.2f})")
        
        if output_path:
            cv2.imwrite(str(output_path), output)
            print(f"[SAVED] {output_path}")
        
        if show:
            cv2.imshow("PCB-Vision-Inspector", output)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return result
    
    def inspect_video(self, video_path: str, output_path: Optional[str] = None, show: bool = True):
        """Inspect video file."""
        print(f"\n[INSPECT] Video: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        writer = None
        if output_path:
            writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        
        frame_count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                result = self.detect(frame)
                output = self.draw_overlay(frame, result)
                
                if writer:
                    writer.write(output)
                
                if show:
                    cv2.imshow("PCB-Vision-Inspector", output)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                if frame_count % 30 == 0:
                    print(f"[PROGRESS] {frame_count}/{total}")
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
    
    def inspect_webcam(self, camera_id: int = 0, output_path: Optional[str] = None):
        """Live webcam inspection."""
        print(f"\n[WEBCAM] Starting camera {camera_id}...")
        print("[INFO] Press 'q' to quit, 's' for screenshot")
        
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise ValueError(f"Failed to open camera {camera_id}")
        
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        writer = None
        if output_path:
            writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                result = self.detect(frame)
                output = self.draw_overlay(frame, result)
                
                if writer:
                    writer.write(output)
                
                cv2.imshow("PCB-Vision-Inspector - Live", output)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    cv2.imwrite(f"screenshot_{int(time.time())}.jpg", output)
                    print("[SAVED] Screenshot")
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="PCB-Vision-Inspector: Defect Inspection")
    
    parser.add_argument('--weights', type=str, required=True, help='Path to model weights')
    
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--image', type=str, help='Path to image')
    input_group.add_argument('--video', type=str, help='Path to video')
    input_group.add_argument('--webcam', type=int, nargs='?', const=0, help='Webcam ID')
    
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--output', type=str, default=None, help='Output path')
    parser.add_argument('--no-show', action='store_true', help='Hide display')
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], default=None)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("\n" + "="*50)
    print("  PCB-Vision-Inspector")
    print("="*50)
    
    inspector = PCBInspector(
        weights_path=args.weights,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device
    )
    
    if args.image:
        inspector.inspect_image(args.image, args.output, not args.no_show)
    elif args.video:
        inspector.inspect_video(args.video, args.output, not args.no_show)
    elif args.webcam is not None:
        inspector.inspect_webcam(args.webcam, args.output)


if __name__ == "__main__":
    main()
