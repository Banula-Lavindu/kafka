"""
Base detector class that all specialized detectors will extend.
"""
import cv2
import torch
import numpy as np
import time
from ultralytics import YOLO

__all__ = ['BaseDetector']

class BaseDetector:
    """Base class for all detectors that provides common functionality."""
    
    def __init__(self, model_path="yolov8n.pt"):
        """Initialize the base detector with a YOLO model."""
        self.model_path = model_path
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.load_model()
        
        # Basic tracking state
        self.tracks = {}  # Object tracks by ID
        self.detection_history = {}  # History of detections
    
    def load_model(self):
        """Load the YOLO model with error handling."""
        try:
            print(f"Loading YOLO model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            print(f"Model loaded successfully on {self.device} with {len(self.model.names)} classes")
            self.class_names = self.model.names
        except Exception as e:
            print(f"Error loading model: {e}")
            raise RuntimeError(f"Failed to load YOLO model from {self.model_path}")
    
    def detect(self, frame, conf=0.25, track=True):
        """Run object detection on a frame."""
        if self.model is None:
            return None
            
        try:
            # Check if tracking is requested but lap module is missing
            if track:
                try:
                    import lap
                    has_lap = True
                except ImportError:
                    has_lap = False
                    print("Warning: 'lap' module not found. Object tracking will be disabled.")
                    print("To enable tracking, install lap: pip install lap")
                    track = False
            
            # Run detection with or without tracking
            if track and has_lap:
                results = self.model.track(frame, persist=True, conf=conf, device=self.device)
            else:
                results = self.model(frame, conf=conf, device=self.device)
                
            return results[0] if results else None
        except Exception as e:
            print(f"Error in detection: {e}")
            return None
    
    def process_frame(self, frame, **kwargs):
        """Process a frame with detection and additional processing.
        This is the main method that should be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement the process_frame method")
    
    def annotate_frame(self, frame, result, **kwargs):
        """Annotate frame with detection results."""
        if result is None or not hasattr(result, 'boxes'):
            return frame
            
        # Draw bounding boxes for detections
        return result.plot()
