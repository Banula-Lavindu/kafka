"""
Line crossing detector implementation.
"""
import cv2
import numpy as np
import time
import json
import sys
import os

# Get the absolute path of the parent directory
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import the base detector - handle the import carefully
try:
    from .base_detector import BaseDetector
except ImportError:
    # If relative import fails, try absolute import
    try:
        from detectors.base_detector import BaseDetector
    except ImportError:
        print("ERROR: Could not import BaseDetector class")
        # Define a dummy BaseDetector for now to prevent hard crash
        class BaseDetector:
            def __init__(self, *args, **kwargs):
                print("WARNING: Using dummy BaseDetector because import failed.")

class LineCrossingDetector(BaseDetector):
    """Detector for objects crossing a defined line."""
    
    def __init__(self, model_path="yolov8n.pt"):
        """Initialize the line crossing detector."""
        super().__init__(model_path)
        self.lines = {}  # Format: {line_id: {"start": (x1,y1), "end": (x2,y2), "color": (b,g,r)}}
        self.object_tracks = {}  # Format: {object_id: [positions]}
        self.track_length = 5  # Keep the last 5 positions for each object
        self.crossed_objects = {}  # Format: {object_id: {"line_id": line_id, "direction": dir, "time": timestamp}}
        self.crossing_counts = {}  # Format: {line_id: {"in": count, "out": count}}
        
        # Initialize crossing counts
        self.reset_counts()
    
    def add_line(self, line_id, start_point, end_point, color=(0, 0, 255)):
        """Add a detection line."""
        self.lines[line_id] = {
            "start": start_point,
            "end": end_point,
            "color": color
        }
        # Initialize counts for this line
        if line_id not in self.crossing_counts:
            self.crossing_counts[line_id] = {"in": 0, "out": 0}
    
    def remove_line(self, line_id):
        """Remove a detection line."""
        if line_id in self.lines:
            del self.lines[line_id]
        if line_id in self.crossing_counts:
            del self.crossing_counts[line_id]
    
    def reset_counts(self):
        """Reset all crossing counts."""
        for line_id in self.lines:
            self.crossing_counts[line_id] = {"in": 0, "out": 0}
        
    def update_track(self, object_id, current_position):
        """Update the track for an object."""
        if object_id not in self.object_tracks:
            self.object_tracks[object_id] = []
            
        # Add current position to track
        self.object_tracks[object_id].append(current_position)
        
        # Keep only the last N positions
        if len(self.object_tracks[object_id]) > self.track_length:
            self.object_tracks[object_id] = self.object_tracks[object_id][-self.track_length:]
    
    def _line_intersection(self, p1, p2, p3, p4):
        """Check if two line segments (p1-p2 and p3-p4) intersect."""
        # Convert to numpy arrays for vector calculations
        p1 = np.array(p1)
        p2 = np.array(p2)
        p3 = np.array(p3)
        p4 = np.array(p4)
        
        # Calculate direction vectors
        r = p2 - p1
        s = p4 - p3
        
        # Calculate the cross product
        rxs = np.cross(r, s)
        
        # Check if lines are parallel
        if abs(rxs) < 1e-8:
            return False
            
        # Calculate intersection parameters
        t = np.cross(p3 - p1, s) / rxs
        u = np.cross(p3 - p1, r) / rxs
        
        # Check if intersection is within line segments
        return (0 <= t <= 1) and (0 <= u <= 1)
    
    def _determine_direction(self, prev_pos, current_pos, line_start, line_end):
        """
        Determine the direction of crossing based on the normal vector of the line.
        Returns 'in' or 'out' based on the actual direction relative to the line.
        """
        # Calculate line vector
        line_vector = np.array(line_end) - np.array(line_start)
        
        # Calculate normal vector (perpendicular to line)
        normal = np.array([-line_vector[1], line_vector[0]])
        
        # Calculate movement vector
        movement = np.array(current_pos) - np.array(prev_pos)
        
        # Determine direction using dot product with normal
        dot_product = np.dot(movement, normal)
        
        # If dot product is positive, movement is in the direction of the normal
        if dot_product > 0:
            return 'in'
        else:
            return 'out'
    
    def check_crossing(self, object_id, current_position):
        """
        Check if object has crossed any of the defined lines.
        Returns a dictionary of crossings if it has.
        """
        # Update the track for this object
        self.update_track(object_id, current_position)
        
        # Need at least 2 positions to detect crossing
        if object_id not in self.object_tracks or len(self.object_tracks[object_id]) < 2:
            return {}
        
        track = self.object_tracks[object_id]
        crossings = {}
        
        # Check for line crossing using the recent track
        for i in range(1, len(track)):
            pos1 = track[i-1]
            pos2 = track[i]
            
            # Check against each line
            for line_id, line in self.lines.items():
                start = line["start"]
                end = line["end"]
                
                # Check if the line segment from previous to current position intersects with the detection line
                if self._line_intersection(pos1, pos2, start, end):
                    # Determine direction of crossing
                    direction = self._determine_direction(pos1, pos2, start, end)
                    
                    # Increment the counter for this direction
                    if line_id in self.crossing_counts:
                        self.crossing_counts[line_id][direction] += 1
                    
                    # Record this crossing
                    crossings[line_id] = {
                        'direction': direction,
                        'position': pos2,
                        'time': time.time()
                    }
                    
        return crossings
    
    def process_frame(self, frame, classes=None, conf=0.25):
        """
        Process a frame with line crossing detection.
        Args:
            frame: The video frame to process
            classes: List of class IDs to detect (None for all)
            conf: Confidence threshold
        Returns:
            processed_frame: The annotated frame
            detections: Dictionary of detections
        """
        # Make a copy of the frame for drawing
        annotated_frame = frame.copy()
        
        # Try to import lap for tracking
        try:
            import lap
            tracking_available = True
        except ImportError:
            tracking_available = False
            print("Warning: Line crossing detection requires object tracking, but lap module is missing.")
            print("Install lap module for full functionality: pip install lap")
        
        # Run detection with tracking if available
        result = self.detect(frame, conf=conf, track=tracking_available)
        if result is None or not hasattr(result, 'boxes'):
            # Draw lines even if no detections
            for line_id, line in self.lines.items():
                cv2.line(annotated_frame, line["start"], line["end"], line["color"], 2)
            return annotated_frame, {}
        
        # Prepare detections dictionary
        detections = {
            'timestamp': time.time(),
            'objects': [],
            'crossings': []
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
            
            # Calculate center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            current_position = (center_x, center_y)
            
            # Add bounding box and class label
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            class_id = int(box.cls.item())
            class_name = self.class_names[class_id]
            cv2.putText(annotated_frame, f"{class_name}", (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # For tracking-based features, check if tracking is available and IDs exist
            track_id = None
            if tracking_available and hasattr(box, 'id') and box.id is not None:
                track_id = int(box.id.item())
                cv2.putText(annotated_frame, f"ID: {track_id}", (x1, y1 - 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Check line crossings for tracked objects
                crossings = self.check_crossing(track_id, current_position)
                
                # Add any crossings to the detection results
                for line_id, crossing in crossings.items():
                    crossing_info = {
                        'object_id': track_id,
                        'line_id': line_id,
                        'direction': crossing['direction'],
                        'position': crossing['position'],
                        'time': crossing['time']
                    }
                    detections['crossings'].append(crossing_info)
                    
                    # Draw a circle at crossing point
                    cv2.circle(annotated_frame, 
                              (int(crossing['position'][0]), int(crossing['position'][1])), 
                              5, (0, 255, 0), -1)
                    
                    # Draw text showing direction
                    cv2.putText(annotated_frame, 
                               f"ID {track_id}: {crossing['direction'].upper()}", 
                               (int(crossing['position'][0]), int(crossing['position'][1]) - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Add this object to detections
            obj_info = {
                'id': track_id if track_id is not None else i,
                'class': class_id,
                'class_name': class_name,
                'confidence': float(box.conf.item()),
                'bbox': [int(coord) for coord in xyxy],
                'center': current_position
            }
            detections['objects'].append(obj_info)
        
        # Draw all lines with counts
        for line_id, line in self.lines.items():
            # Draw the line
            cv2.line(annotated_frame, line["start"], line["end"], line["color"], 2)
            
            # Draw counts if available
            if line_id in self.crossing_counts:
                counts = self.crossing_counts[line_id]
                midpoint = (
                    (line["start"][0] + line["end"][0]) // 2,
                    (line["start"][1] + line["end"][1]) // 2
                )
                cv2.putText(annotated_frame, 
                           f"In: {counts['in']} Out: {counts['out']}", 
                           (midpoint[0] - 50, midpoint[1] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add detections counts at the top
        cv2.putText(annotated_frame, 
                   f"Objects: {len(detections['objects'])}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
        return annotated_frame, detections
    
    def get_line_counts(self):
        """Get the current crossing counts for all lines."""
        return self.crossing_counts
    
    def get_lines(self):
        """Get all defined lines."""
        return self.lines
