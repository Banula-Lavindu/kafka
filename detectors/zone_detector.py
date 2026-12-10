"""
Zone detection implementation for monitoring object presence in defined areas.
"""
import cv2
import numpy as np
import time
import sys
import os

# Get the absolute path of the parent directory
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if (parent_dir not in sys.path):
    sys.path.insert(0, parent_dir)

# Import the base detector
try:
    from .base_detector import BaseDetector
except ImportError:
    try:
        from detectors.base_detector import BaseDetector
    except ImportError:
        print("ERROR: Could not import BaseDetector class")
        # Define a dummy BaseDetector class
        class BaseDetector:
            def __init__(self, *args, **kwargs):
                print("WARNING: Using dummy BaseDetector class")
                self.class_names = {}
            
            def detect(self, *args, **kwargs):
                return None

class ZoneDetector(BaseDetector):
    """Detector for objects entering or leaving defined zones."""
    
    def __init__(self, model_path="yolov8n.pt"):
        """Initialize the zone detector."""
        super().__init__(model_path)
        self.zones = {}  # Format: {zone_id: {"points": [(x1,y1), ...], "color": (b,g,r)}}
        self.zone_objects = {}  # Format: {zone_id: {object_id: enter_time}}
        self.object_zones = {}  # Format: {object_id: {zone_id: True/False}}
        
        # Zone counting stats
        self.zone_stats = {}  # Format: {zone_id: {"current": count, "total": count, "max": max_count}}
    
    def add_zone(self, zone_id, points, color=(0, 255, 0), alpha=0.2):
        """Add a detection zone defined by points."""
        self.zones[zone_id] = {
            "points": points,
            "color": color,
            "alpha": alpha
        }
        # Initialize stats and objects for this zone
        self.zone_objects[zone_id] = {}
        self.zone_stats[zone_id] = {"current": 0, "total": 0, "max": 0}
    
    def remove_zone(self, zone_id):
        """Remove a detection zone."""
        if zone_id in self.zones:
            del self.zones[zone_id]
        if zone_id in self.zone_objects:
            del self.zone_objects[zone_id]
        if zone_id in self.zone_stats:
            del self.zone_stats[zone_id]
    
    def reset_stats(self):
        """Reset all zone statistics."""
        for zone_id in self.zones:
            self.zone_objects[zone_id] = {}
            self.zone_stats[zone_id] = {"current": 0, "total": 0, "max": 0}
    
    def point_in_polygon(self, point, polygon):
        """Check if a point is inside a polygon using ray casting algorithm."""
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def check_object_in_zones(self, object_id, position):
        """Check if an object is in any zone and update zone objects."""
        # Initialize object zone dictionary if needed
        if object_id not in self.object_zones:
            self.object_zones[object_id] = {}
        
        # Check each zone
        for zone_id, zone in self.zones.items():
            # Check if object is in this zone
            in_zone = self.point_in_polygon(position, zone["points"])
            
            # Check for zone entry (wasn't in zone before, but is now)
            if zone_id not in self.object_zones[object_id]:
                self.object_zones[object_id][zone_id] = False
                
            was_in_zone = self.object_zones[object_id][zone_id]
            
            if in_zone and not was_in_zone:
                # Object has entered the zone
                self.zone_objects[zone_id][object_id] = time.time()
                self.zone_stats[zone_id]["current"] += 1
                self.zone_stats[zone_id]["total"] += 1
                
                # Update max count if needed
                if self.zone_stats[zone_id]["current"] > self.zone_stats[zone_id]["max"]:
                    self.zone_stats[zone_id]["max"] = self.zone_stats[zone_id]["current"]
            
            elif not in_zone and was_in_zone:
                # Object has left the zone
                if object_id in self.zone_objects[zone_id]:
                    del self.zone_objects[zone_id][object_id]
                    self.zone_stats[zone_id]["current"] -= 1
            
            # Update object zone status
            self.object_zones[object_id][zone_id] = in_zone
    
    def process_frame(self, frame, classes=None, conf=0.25):
        """
        Process a frame with zone detection.
        Args:
            frame: The video frame to process
            classes: List of class IDs to detect (None for all)
            conf: Confidence threshold
        Returns:
            processed_frame: The annotated frame
            detections: Dictionary of detections
        """
        # Create a copy of the frame for overlay
        annotated_frame = frame.copy()
        overlay = frame.copy()
        
        # Draw all zones with transparency
        for zone_id, zone in self.zones.items():
            # Draw filled polygon
            pts = np.array(zone["points"], np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts], zone["color"])
            
            # Add status text in the center of the zone
            if zone_id in self.zone_stats:
                # Calculate centroid of the zone
                centroid_x = sum(p[0] for p in zone["points"]) // len(zone["points"])
                centroid_y = sum(p[1] for p in zone["points"]) // len(zone["points"])
                
                # Add text with zone stats
                stats = self.zone_stats[zone_id]
                cv2.putText(annotated_frame, f"Zone {zone_id}: {stats['current']}/{stats['total']}",
                           (centroid_x - 60, centroid_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Apply transparency
        for zone_id, zone in self.zones.items():
            alpha = zone["alpha"]
            annotated_frame = cv2.addWeighted(overlay, alpha, annotated_frame, 1 - alpha, 0)
            
            # Draw zone outline
            pts = np.array(zone["points"], np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(annotated_frame, [pts], True, zone["color"], 2)
        
        # Try to import lap for tracking
        try:
            import lap
            tracking_available = True
        except ImportError:
            tracking_available = False
            print("Warning: Zone detection works best with object tracking, but lap module is missing.")
            print("Install lap module for full functionality: pip install lap")
        
        # Run detection with tracking if available
        result = self.detect(frame, conf=conf, track=tracking_available)
        if result is None or not hasattr(result, 'boxes'):
            return annotated_frame, {}
        
        # Prepare detections dictionary
        detections = {
            'timestamp': time.time(),
            'objects': [],
            'zones': {}
        }
        
        # Initialize zone occupancy
        for zone_id in self.zones:
            detections['zones'][zone_id] = {
                'objects': [],
                'count': 0
            }
        
        # Process each detected object
        boxes = result.boxes
        for i in range(len(boxes)):
            # Get detection info
            box = boxes[i]
            
            # Skip if class filtering is active and this class is not in the list
            if classes is not None and int(box.cls.item()) not in classes:
                continue
                
            # Extract coordinates and tracking ID
            xyxy = box.xyxy.cpu().numpy()[0]
            x1, y1, x2, y2 = map(int, xyxy)
            
            # Calculate bottom center point (feet position)
            center_x = (x1 + x2) // 2
            center_y = y2  # Bottom of the bounding box
            position = (center_x, center_y)
            
            # Add bounding box and class label
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            class_id = int(box.cls.item())
            class_name = self.class_names[class_id]
            cv2.putText(annotated_frame, f"{class_name}", (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # For tracking features
            track_id = None
            if tracking_available and hasattr(box, 'id') and box.id is not None:
                track_id = int(box.id.item())
                cv2.putText(annotated_frame, f"ID: {track_id}", (x1, y1 - 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Check if object is in any zone
                self.check_object_in_zones(track_id, position)
            
            # Check each zone directly (for non-tracked objects)
            in_zones = {}
            for zone_id, zone in self.zones.items():
                in_zone = self.point_in_polygon(position, zone["points"])
                in_zones[zone_id] = in_zone
                
                # For non-tracked objects, just increment the count if in zone
                if in_zone and not tracking_available:
                    detections['zones'][zone_id]['count'] += 1
                    detections['zones'][zone_id]['objects'].append(i)  # Use index as ID
            
            # Add to detection results
            obj_info = {
                'id': track_id if track_id is not None else i,
                'class': class_id,
                'class_name': class_name,
                'confidence': float(box.conf.item()),
                'bbox': [int(coord) for coord in xyxy],
                'position': position,
                'zones': in_zones
            }
            
            # Add object to zone list if in zone
            if tracking_available and track_id is not None and track_id in self.object_zones:
                for zone_id, in_zone in self.object_zones[track_id].items():
                    if in_zone:
                        detections['zones'][zone_id]['objects'].append(track_id)
                        detections['zones'][zone_id]['count'] += 1
            
            detections['objects'].append(obj_info)
            
        # Draw counts at the top of the frame
        total_objects = len(detections['objects'])
        cv2.putText(annotated_frame, 
                   f"Total Objects: {total_objects}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                   
        return annotated_frame, detections
    
    def get_zone_stats(self):
        """Get the current statistics for all zones."""
        return self.zone_stats

# Make this class available when importing from this module
__all__ = ['ZoneDetector']
