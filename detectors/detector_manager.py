"""
Detector manager to coordinate detection modules for the Kafka server.
"""
import cv2
import numpy as np
import time
import threading
import json
import random
import sys
import os

# Get the parent directory
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import detector classes with proper error handling
try:
    from .base_detector import BaseDetector
except ImportError:
    try:
        from detectors.base_detector import BaseDetector
    except ImportError:
        print("ERROR: Could not import BaseDetector class")
        class BaseDetector:
            def __init__(self, *args, **kwargs):
                print("WARNING: Using dummy BaseDetector")

try:
    from .line_detector import LineCrossingDetector
except ImportError:
    try:
        from detectors.line_detector import LineCrossingDetector
    except ImportError:
        print("ERROR: Could not import LineCrossingDetector class")
        class LineCrossingDetector(BaseDetector):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                print("WARNING: Using dummy LineCrossingDetector")

try:
    from .zone_detector import ZoneDetector
except ImportError:
    try:
        from detectors.zone_detector import ZoneDetector
    except ImportError:
        print("ERROR: Could not import ZoneDetector class")
        class ZoneDetector(BaseDetector):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                print("WARNING: Using dummy ZoneDetector")

try:
    from .fire_detector import FireDetector
except ImportError:
    try:
        from detectors.fire_detector import FireDetector
    except ImportError:
        print("ERROR: Could not import FireDetector class")
        class FireDetector(BaseDetector):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                print("WARNING: Using dummy FireDetector")

try:
    from .object_counter import ObjectCounter
except ImportError:
    try:
        from detectors.object_counter import ObjectCounter
    except ImportError:
        print("ERROR: Could not import ObjectCounter class")
        class ObjectCounter(BaseDetector):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                print("WARNING: Using dummy ObjectCounter")

class DetectorManager:
    """
    Manager class that coordinates multiple detection modules.
    """
    
    def __init__(self, model_path="yolov8n.pt", device=None):
        """Initialize the detector manager."""
        self.model_path = model_path
        self.device = device
        
        # Initialize detectors
        self.line_detector = LineCrossingDetector(model_path)
        self.zone_detector = ZoneDetector(model_path)
        self.fire_detector = FireDetector(model_path)
        self.counter = ObjectCounter(model_path)
        
        # State management
        self.enabled_detectors = {
            'line_detection': True,
            'zone_detection': True,
            'fire_detection': True,
            'object_counting': True
        }
        
        # Camera-specific settings
        self.camera_settings = {}
        
        # Thread lock for detector access
        self.detector_lock = threading.Lock()
        
        # Example line setup for all cameras
        self.default_line = [(100, 300), (900, 300)]
        
        # Example zone setup for all cameras
        self.default_zone = [(100, 100), (400, 100), (400, 400), (100, 400)]
        
        print(f"DetectorManager initialized with device: {device if device else 'default'}")
    
    def setup_camera(self, camera_id, name=None):
        """
        Set up detection settings for a specific camera.
        """
        if camera_id not in self.camera_settings:
            # Add default settings for this camera
            self.camera_settings[camera_id] = {
                'name': name or f"Camera {camera_id}",
                'lines': {
                    'default': {
                        'points': self.default_line,
                        'color': (0, 0, 255)
                    }
                },
                'zones': {
                    'default': {
                        'points': self.default_zone,
                        'color': (0, 255, 0),
                        'alpha': 0.2
                    }
                }
            }
            
            # Set up line detector for this camera
            with self.detector_lock:
                self.line_detector.add_line(
                    f"{camera_id}_default",
                    self.default_line[0],
                    self.default_line[1]
                )
                
                # Set up zone detector for this camera
                self.zone_detector.add_zone(
                    f"{camera_id}_default",
                    self.default_zone
                )
    
    def add_line(self, camera_id, line_id, start_point, end_point, color=(0, 0, 255)):
        """Add a detection line for a specific camera."""
        if camera_id not in self.camera_settings:
            self.setup_camera(camera_id)
        
        # Add line to camera settings
        self.camera_settings[camera_id]['lines'][line_id] = {
            'points': [start_point, end_point],
            'color': color
        }
        
        # Add line to detector
        with self.detector_lock:
            self.line_detector.add_line(
                f"{camera_id}_{line_id}",
                start_point,
                end_point,
                color
            )
    
    def add_zone(self, camera_id, zone_id, points, color=(0, 255, 0), alpha=0.2):
        """Add a detection zone for a specific camera."""
        if camera_id not in self.camera_settings:
            self.setup_camera(camera_id)
        
        # Add zone to camera settings
        self.camera_settings[camera_id]['zones'][zone_id] = {
            'points': points,
            'color': color,
            'alpha': alpha
        }
        
        # Add zone to detector
        with self.detector_lock:
            self.zone_detector.add_zone(
                f"{camera_id}_{zone_id}",
                points,
                color,
                alpha
            )
    
    def process_frame(self, frame, camera_id, conf=0.35):
        """
        Process a frame using enabled detectors.
        Args:
            frame: The video frame to process
            camera_id: Identifier for the camera source
            conf: Confidence threshold
        Returns:
            processed_frame: The annotated frame
            detection_results: Dictionary of detection results
        """
        # Make sure this camera is set up
        if camera_id not in self.camera_settings:
            self.setup_camera(camera_id)
        
        camera_name = self.camera_settings[camera_id].get('name', f"Camera {camera_id}")
        
        # Initialize the processed frame and detection results
        processed_frame = frame.copy()
        detection_results = {
            'timestamp': time.time(),
            'camera_id': camera_id,
            'camera_name': camera_name,
            'detections': {}
        }
        
        # Apply each enabled detector
        with self.detector_lock:
            # Line crossing detection
            if self.enabled_detectors['line_detection']:
                line_frame, line_results = self.line_detector.process_frame(frame, conf=conf)
                processed_frame = line_frame
                detection_results['detections']['line_crossing'] = line_results
            
            # Zone detection
            if self.enabled_detectors['zone_detection']:
                # Process with zone detector
                zone_frame, zone_results = self.zone_detector.process_frame(processed_frame, conf=conf)
                processed_frame = zone_frame
                detection_results['detections']['zones'] = zone_results
            
            # Object counting
            if self.enabled_detectors['object_counting']:
                # Process with counter
                count_frame, count_results = self.counter.process_frame(processed_frame, conf=conf)
                processed_frame = count_frame
                detection_results['detections']['counts'] = count_results
            
            # Fire detection (always apply last for best visual effect)
            if self.enabled_detectors['fire_detection']:
                # Process with fire detector
                fire_frame, fire_results = self.fire_detector.process_frame(
                    processed_frame, camera_name=camera_name, conf=conf
                )
                processed_frame = fire_frame
                detection_results['detections']['fire'] = fire_results
        
        # Add camera name to the frame
        cv2.putText(processed_frame, f"Camera: {camera_name}", 
                   (10, processed_frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return processed_frame, detection_results
    
    def toggle_detector(self, detector_name, enabled=None):
        """Toggle or set the state of a specific detector."""
        if detector_name in self.enabled_detectors:
            if enabled is not None:
                self.enabled_detectors[detector_name] = enabled
            else:
                self.enabled_detectors[detector_name] = not self.enabled_detectors[detector_name]
            return self.enabled_detectors[detector_name]
        return None
    
    def get_status(self):
        """Get the status of all detectors."""
        status = {
            'enabled_detectors': self.enabled_detectors,
            'cameras': list(self.camera_settings.keys()),
            'fire_detection': self.fire_detector.get_detection_status(),
            'line_counts': self.line_detector.get_line_counts(),
            'zone_stats': self.zone_detector.get_zone_stats(),
            'object_counts': self.counter.get_counts()
        }
        return status

# Make this class available when importing from this module
__all__ = ['DetectorManager']
