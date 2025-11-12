#!/usr/bin/env python3
"""
PCB-Vision-Inspector: Training Module
=====================================
Transfer learning script for training YOLOv5 on custom PCB defect dataset.

Author: Thomas K.
Date: December 2025
License: MIT
"""

import argparse
import os
import sys
import yaml
import torch
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

from ultralytics import YOLO


class PCBDefectTrainer:
    """
    Trainer class for PCB defect detection using YOLOv5.
    Supports transfer learning from pretrained weights.
    """
    
    MODEL_VARIANTS = {
        'nano': 'yolov5n.pt',
        'small': 'yolov5s.pt',
        'medium': 'yolov5m.pt',
        'large': 'yolov5l.pt',
        'xlarge': 'yolov5x.pt'
    }
    
    def __init__(
        self,
        data_config: str = 'data/data.yaml',
        model_size: str = 'small',
        pretrained_weights: Optional[str] = None,
        output_dir: str = 'outputs',
        experiment_name: Optional[str] = None
    ):
        """
        Initialize the PCB Defect Trainer.
        
        Args:
            data_config: Path to data.yaml configuration file
            model_size: Model variant ('nano', 'small', 'medium', 'large', 'xlarge')
            pretrained_weights: Optional path to custom pretrained weights
            output_dir: Directory for saving training outputs
            experiment_name: Name for this training experiment
        """
        self.data_config = Path(data_config)
        self.output_dir = Path(output_dir)
        self.model_size = model_size
        
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"pcb_defect_{model_size}_{timestamp}"
        self.experiment_name = experiment_name
        
        if pretrained_weights:
            self.weights = pretrained_weights
        else:
            self.weights = self.MODEL_VARIANTS.get(model_size, 'yolov5s.pt')
        
        self._validate_config()
        self._load_model()
        
        print(f"[INFO] PCBDefectTrainer initialized")
        print(f"[INFO] Model: {self.weights}")
        print(f"[INFO] Data config: {self.data_config}")
    
    def _validate_config(self) -> None:
        """Validate the data configuration file."""
        if not self.data_config.exists():
            raise FileNotFoundError(f"Data config not found: {self.data_config}")
        
        with open(self.data_config, 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['train', 'val', 'nc', 'names']
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing required key in data.yaml: {key}")
        
        print(f"[INFO] Classes: {config['names']}")
    
    def _load_model(self) -> None:
        """Load the YOLO model."""
        print(f"[INFO] Loading model: {self.weights}")
        self.model = YOLO(self.weights)
    
    def train(
        self,
        epochs: int = 100,
        batch_size: int = 16,
        image_size: int = 640,
        learning_rate: float = 0.01,
        patience: int = 50,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train the model on PCB defect dataset.
        """
        print("\n" + "="*60)
        print("  PCB-Vision-Inspector Training")
        print("="*60)
        
        # Check GPU
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"[GPU] Using: {gpu_name}")
        else:
            print("[CPU] Training on CPU (this will be slow)")
        
        # Training configuration
        train_config = {
            'data': str(self.data_config.absolute()),
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': image_size,
            'lr0': learning_rate,
            'patience': patience,
            'project': str(self.output_dir),
            'name': self.experiment_name,
            'exist_ok': True,
            'plots': True,
            'verbose': True,
            'device': 0 if torch.cuda.is_available() else 'cpu',
        }
        train_config.update(kwargs)
        
        print(f"\n[CONFIG] Epochs: {epochs}, Batch: {batch_size}, ImgSize: {image_size}")
        print(f"[TRAINING] Starting...\n")
        
        results = self.model.train(**train_config)
        
        print("\n[INFO] Training complete!")
        print(f"[INFO] Best weights saved to: {self.output_dir}/{self.experiment_name}/weights/best.pt")
        
        return results
    
    def validate(self, weights_path: Optional[str] = None) -> Dict[str, Any]:
        """Run validation on trained model."""
        if weights_path:
            model = YOLO(weights_path)
        else:
            best_weights = self.output_dir / self.experiment_name / "weights" / "best.pt"
            model = YOLO(str(best_weights)) if best_weights.exists() else self.model
        
        return model.val(data=str(self.data_config.absolute()))
    
    def export(self, format: str = 'onnx', weights_path: Optional[str] = None) -> str:
        """Export model to different formats."""
        if weights_path:
            model = YOLO(weights_path)
        else:
            best_weights = self.output_dir / self.experiment_name / "weights" / "best.pt"
            model = YOLO(str(best_weights))
        
        return model.export(format=format)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PCB-Vision-Inspector: Train YOLOv5 for PCB defect detection"
    )
    
    parser.add_argument('--data', type=str, default='data/data.yaml', help='Path to data.yaml')
    parser.add_argument('--model', type=str, default='small', 
                        choices=['nano', 'small', 'medium', 'large', 'xlarge'])
    parser.add_argument('--weights', type=str, default=None, help='Custom pretrained weights')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--output', type=str, default='outputs')
    parser.add_argument('--name', type=str, default=None, help='Experiment name')
    parser.add_argument('--export', type=str, default=None, choices=['onnx', 'torchscript'])
    
    return parser.parse_args()


def main():
    args = parse_arguments()
    
    trainer = PCBDefectTrainer(
        data_config=args.data,
        model_size=args.model,
        pretrained_weights=args.weights,
        output_dir=args.output,
        experiment_name=args.name
    )
    
    trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.img_size,
        learning_rate=args.lr,
        patience=args.patience
    )
    
    trainer.validate()
    
    if args.export:
        trainer.export(format=args.export)


if __name__ == "__main__":
    main()
