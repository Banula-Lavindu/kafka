"""
Object counter implementation for counting different classes of objects in video frames.
"""
import cv2
import numpy as np
import time
import sys
import os
from collections import Counter

# Get the absolute path of the parent directory
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import the base detector properly
try:
    from .base_detector import BaseDetector
except ImportError:
    try:
        from detectors.base_detector import BaseDetector
    except ImportError:
        print("ERROR: Could not import BaseDetector class")
        # Define a dummy BaseDetector
        class BaseDetector:
            def __init__(self, *args, **kwargs):
                self.class_names = {}
                print("WARNING: Using dummy BaseDetector because import failed")

class ObjectCounter(BaseDetector):
    """Counter for objects in video frames."""
    
    def __init__(self, model_path="yolov8n.pt"):
        """Initialize the object counter."""
        super().__init__(model_path)
        
        # Counter settings
        self.count_history = []  # List of historical counts for smoothing
        self.history_length = 10  # Number of frames to keep in history
        self.current_counts = {}  # Current counts by class id
        self.cumulative_counts = {}  # Total counts since start
        self.class_colors = {}  # Colors for each class
        self.count_threshold = 0.4  # Confidence threshold for counting
        
        # Initialize colors for common classes
        self.initialize_class_colors()
        
    def initialize_class_colors(self):
        """Initialize colors for different object classes."""
        # Generate colors for all possible classes
        np.random.seed(42)  # For consistent colors between runs
        
        for class_id in self.class_names:
            # Generate a random bright color
            color = np.random.randint(0, 255, size=3).tolist()
            # Ensure good visibility by making sure at least one component is bright
            if max(color) < 150:
                brightest_idx = color.index(max(color))
                color[brightest_idx] = 255
            self.class_colors[class_id] = color
    
    def update_counts(self, detections):
        """Update object counts based on detections."""
        # Create a counter for this frame
        frame_counts = Counter()
        
        # Count objects by class
        for det in detections:
            class_id = det['class']
            confidence = det['confidence']
            
            # Only count if confidence is above threshold
            if confidence > self.count_threshold:
                frame_counts[class_id] += 1
                
                # Update cumulative counts
                if class_id not in self.cumulative_counts:
                    self.cumulative_counts[class_id] = 0
                self.cumulative_counts[class_id] += 1
        
        # Add to history and trim
        self.count_history.append(dict(frame_counts))
        if len(self.count_history) > self.history_length:
            self.count_history = self.count_history[-self.history_length:]
        
        # Calculate current counts using a moving average for stability
        self.current_counts = {}
        if self.count_history:
            # Count occurrences of each class across recent frames
            for counts in self.count_history:
                for class_id, count in counts.items():
                    if class_id not in self.current_counts:
                        self.current_counts[class_id] = 0
                    self.current_counts[class_id] += count
            
            # Divide by number of frames to get average
            for class_id in self.current_counts:
                self.current_counts[class_id] = self.current_counts[class_id] // len(self.count_history)
    
    def process_frame(self, frame, classes=None, conf=0.25):
        """
        Process a frame with object counting.
        Args:
            frame: The video frame to process
            classes: List of class IDs to detect (None for all)
            conf: Confidence threshold
        Returns:
            processed_frame: The annotated frame
            detections: Dictionary of detections
        """
        # Create a copy of the frame for annotations
        annotated_frame = frame.copy()
        
        # Run detection
        result = self.detect(frame, conf=conf, track=False)
        if result is None or not hasattr(result, 'boxes'):
            # Return empty detections if no objects detected
            return annotated_frame, {
                'timestamp': time.time(),
                'counts': {},
                'class_names': self.class_names
            }
        
        # Extract detections
        detections = []
        boxes = result.boxes
        for i in range(len(boxes)):
            # Get detection info
            box = boxes[i]
            
            # Skip if class filtering is active and this class is not in the list
            class_id = int(box.cls.item())
            if classes is not None and class_id not in classes:
                continue
                
            # Extract coordinates
            xyxy = box.xyxy.cpu().numpy()[0]
            x1, y1, x2, y2 = map(int, xyxy)
            confidence = float(box.conf.item())
            
            # Add to detection list
            detection = {
                'class': class_id,
                'class_name': self.class_names[class_id],
                'confidence': confidence,
                'bbox': [x1, y1, x2, y2]
            }
            detections.append(detection)
            
            # Draw bounding box with class name
            color = self.class_colors.get(class_id, [0, 255, 0])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Add text with class name and confidence
            label = f"{self.class_names[class_id]}: {confidence:.2f}"
            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Update object counts
        self.update_counts(detections)
        
        # Draw count information at the top
        y_offset = 30
        cv2.putText(annotated_frame, "Object Counts:", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add counts for each class
        for class_id, count in sorted(self.current_counts.items(), key=lambda x: x[1], reverse=True):
            if count > 0:  # Only show non-zero counts
                y_offset += 30
                class_name = self.class_names.get(class_id, f"Class {class_id}")
                color = self.class_colors.get(class_id, [0, 255, 0])
                
                # Add count text
                cv2.putText(annotated_frame, f"{class_name}: {count}", (20, y_offset), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Prepare results for return
        count_results = {
            'timestamp': time.time(),
            'counts': self.current_counts.copy(),
            'class_names': self.class_names
        }
        
        return annotated_frame, count_results
    
    def reset_counts(self):
        """Reset all counts."""
        self.count_history = []
        self.current_counts = {}
        self.cumulative_counts = {}
    
    def get_counts(self):
        """Get current object counts."""
        return {
            'current': self.current_counts,
            'cumulative': self.cumulative_counts,
            'class_names': self.class_names
        }

# Export the class properly
__all__ = ['ObjectCounter']
