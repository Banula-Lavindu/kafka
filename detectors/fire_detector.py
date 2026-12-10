"""
Fire detection implementation for identifying fire and smoke in video frames.
"""
import cv2
import numpy as np
import time
import os
import base64
import threading
import smtplib
import sys
from email.message import EmailMessage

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

# Try to import Gemini AI components
GEMINI_AVAILABLE = False
try:
    # Suppress import error warnings as these are optional dependencies
    import importlib.util
    if importlib.util.find_spec("langchain_core") and importlib.util.find_spec("langchain_google_genai"):
        from langchain_core.messages import HumanMessage
        from langchain_google_genai import ChatGoogleGenerativeAI
        GEMINI_AVAILABLE = True
    else:
        print("Warning: LangChain modules not available. Advanced fire analysis will be disabled.")
except ImportError:
    print("Warning: LangChain modules not available. Advanced fire analysis will be disabled.")

class FireDetector(BaseDetector):
    """Detector for fire and smoke in video frames."""
    
    def __init__(self, model_path="yolov8n.pt", use_ai=True):
        """Initialize the fire detector."""
        super().__init__(model_path)
        
        # Fire detection settings
        self.fire_classes = ['fire', 'smoke', 'flame']
        self.fire_class_ids = self._get_fire_class_ids()
        self.fire_detected = False
        self.last_detection_time = 0
        self.detection_cooldown = 5  # Seconds between detections
        
        # Configure email settings
        self.configure_email_settings()
        
        # Flag to enable/disable AI analysis
        self.use_ai = use_ai and GEMINI_AVAILABLE
        self.analysis_in_progress = False
        self.fire_analysis_results = None
        self.IMAGE_PATH = "latest_fire_frame.jpg"
        
        # Initialize Gemini AI if available and enabled
        if self.use_ai:
            try:
                # API key must come from the environment; never hard-code it
                if not os.environ.get("GOOGLE_API_KEY"):
                    raise RuntimeError("GOOGLE_API_KEY environment variable is not set")
                self.gemini_model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
                print("✅ Fire detector: Gemini AI initialized")
            except Exception as e:
                print(f"❌ Fire detector: Error initializing AI: {e}")
                self.gemini_model = None
                self.use_ai = False
        else:
            self.gemini_model = None
    
    def _get_fire_class_ids(self):
        """Get class IDs for fire-related classes in the model."""
        fire_ids = []
        for i, name in self.class_names.items():
            if any(fire_class.lower() in name.lower() for fire_class in self.fire_classes):
                fire_ids.append(i)
        return fire_ids if fire_ids else [0]  # Default to class 0 if none found
    
    def configure_email_settings(self, sender=None, password=None, recipient=None):
        """Configure email settings for alerts."""
        # Default or provided settings
        self.EMAIL_SENDER = sender or "alerts@example.com"
        self.EMAIL_PASSWORD = password or "password"
        self.EMAIL_RECEIVER = recipient or "recipient@example.com"
        
        # Set send interval
        self.SEND_INTERVAL = 30  # Send alert every 30 seconds max
        self.last_sent_time = 0
    
    def send_email_alert(self, subject, body, camera_name):
        """Sends an email alert with the detected fire/smoke image."""
        if not os.path.exists(self.IMAGE_PATH):
            print("⚠️ Email alert skipped: No image file found.")
            return

        try:
            # Add camera name to subject
            camera_subject = f"{subject} - {camera_name}"
            camera_subject = camera_subject.replace("\n", " ").replace("\r", "").strip()

            msg = EmailMessage()
            msg["Subject"] = camera_subject
            msg["From"] = self.EMAIL_SENDER
            msg["To"] = self.EMAIL_RECEIVER
            msg.set_content(body)

            with open(self.IMAGE_PATH, "rb") as img_file:
                msg.add_attachment(img_file.read(), maintype="image", subtype="jpeg", filename="fire_alert.jpg")

            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login(self.EMAIL_SENDER, self.EMAIL_PASSWORD)
                server.send_message(msg)

            print(f"📧 AI Email Alert Sent Successfully for {camera_name}!")
            self.last_sent_time = time.time()

        except Exception as e:
            print(f"❌ Failed to send email: {e}")
    
    def analyze_with_gemini(self, frame, camera_name="Current Camera"):
        """Analyzes the frame to check for fire or smoke using Gemini AI"""
        if self.gemini_model is None:
            print("⚠️ Gemini AI not available for fire analysis")
            return

        try:
            self.analysis_in_progress = True
            
            # Save the frame for analysis and potential email
            cv2.imwrite(self.IMAGE_PATH, frame)
            
            with open(self.IMAGE_PATH, "rb") as img_file:
                base64_image = base64.b64encode(img_file.read()).decode("utf-8")

            message = HumanMessage(
                content=[
                    {"type": "text", "text": f"""
                    Analyze the image from camera '{camera_name}' and determine if fire or smoke is present.
                    If fire or smoke is detected, generate a complete email automatically.
                    - Write a **clear and urgent subject** (avoid long text).
                    - Write a **professional but urgent email body**.
                    - Mention that the fire was detected on camera: '{camera_name}'.
                    - **Include emergency contact numbers** for Fire Department and Emergency Services.
                    - If no fire or smoke is detected, simply respond with "No fire detected."
                    """},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            )

            response = self.gemini_model.invoke([message])
            result = response.content.strip()
            
            if "No fire detected" in result:
                self.fire_detected = False
                print(f"✅ No fire detected on {camera_name}.")
                self.fire_analysis_results = None
                return
            
            # Fire detected
            self.fire_detected = True
            self.fire_analysis_results = result

            # Extract subject and body automatically
            lines = result.split("\n")
            subject = lines[0] if len(lines) > 0 else "Fire Alert!"
            body = "\n".join(lines[1:]) if len(lines) > 1 else "Possible fire detected. Take immediate action."

            # Send email alert if cooldown period has passed
            current_time = time.time()
            if current_time - self.last_sent_time >= self.SEND_INTERVAL:
                self.send_email_alert(subject, body, camera_name)

        except Exception as e:
            print(f"⚠️ Fire Analysis Error: {e}")
        finally:
            self.analysis_in_progress = False
    
    def process_frame(self, frame, camera_name="Current Camera", conf=0.35):
        """
        Process a frame for fire detection.
        Args:
            frame: The video frame to process
            camera_name: Name of the camera (for alerts)
            conf: Confidence threshold
        Returns:
            processed_frame: The annotated frame
            detections: Dictionary of detections
        """
        # Create a copy of the frame for annotations
        annotated_frame = frame.copy()
        
        # Run object detection without tracking for fire detection
        # Fire doesn't need tracking as it's more about detecting the presence
        result = self.detect(frame, conf=conf, track=False)
        
        # Initialize detection results
        detection_info = {
            'timestamp': time.time(),
            'fire_detected': False,
            'confidence': 0.0,
            'bbox': None
        }
        
        # Add status text to the frame
        cv2.putText(annotated_frame, "Fire Detection ACTIVE", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Process detection result
        if result is not None and hasattr(result, 'boxes'):
            boxes = result.boxes
            
            # Look for fire-related classes
            highest_conf = 0
            fire_box = None
            
            for i in range(len(boxes)):
                box = boxes[i]
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                
                # Check for fire classes or very high confidence in any class (potential fire)
                if class_id in self.fire_class_ids or (self.class_names[class_id].lower() in self.fire_classes):
                    # If confidence is higher than what we've seen, update
                    if confidence > highest_conf:
                        highest_conf = confidence
                        xyxy = box.xyxy.cpu().numpy()[0]
                        fire_box = [int(coord) for coord in xyxy]
            
            # If fire is detected with sufficient confidence
            if highest_conf > conf:
                # Update fire detection status
                self.fire_detected = True
                self.last_detection_time = time.time()
                
                # Update detection info
                detection_info['fire_detected'] = True
                detection_info['confidence'] = highest_conf
                detection_info['bbox'] = fire_box
                
                # Draw the fire bounding box
                if fire_box:
                    x1, y1, x2, y2 = fire_box
                    # Create a flashing effect for the fire alert
                    flash_intensity = int(127 + 127 * np.sin(time.time() * 5))
                    alert_color = (0, 0, flash_intensity)
                    
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), alert_color, 3)
                    cv2.putText(annotated_frame, f"FIRE {highest_conf:.2f}", 
                              (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, alert_color, 2)
            
                # Add fire alert text
                # Create a flashing effect for the fire alert
                flash_intensity = int(127 + 127 * np.sin(time.time() * 5))
                alert_color = (0, 0, flash_intensity)
                
                cv2.putText(annotated_frame, "FIRE DETECTED!", 
                          (frame.shape[1] // 2 - 120, 60), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1, alert_color, 3, cv2.LINE_AA)
                
                # Create a red border around the frame
                border_thickness = 10
                h, w = frame.shape[:2]
                cv2.rectangle(annotated_frame, (0, 0), (w, h), alert_color, border_thickness)
                
                # Add a timestamp for when fire was detected
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                cv2.putText(annotated_frame, f"Fire detected at {timestamp}", 
                          (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # If we just detected fire or it was detected recently
        if self.fire_detected:
            # Check if we need to reset fire detection
            if time.time() - self.last_detection_time > 10:
                print("No fire detected for 10 seconds, resetting fire detection state")
                self.fire_detected = False
                
            # If AI analysis is enabled, send for analysis if enough time has passed
            elif self.use_ai and self.gemini_model is not None:
                current_time = time.time()
                # Send for AI analysis if enough time has passed and not already analyzing
                if (current_time - self.last_sent_time >= self.SEND_INTERVAL and 
                    not self.analysis_in_progress):
                    
                    # Create a copy of the frame for the analysis thread
                    frame_copy = frame.copy()
                    thread = threading.Thread(target=self.analyze_with_gemini, 
                                             args=(frame_copy, camera_name))
                    thread.daemon = True
                    thread.start()
        
        # Add AI analysis result if available
        if self.fire_analysis_results:
            lines = self.fire_analysis_results.split("\n")
            y_pos = 120
            for line in lines[:3]:  # Show first 3 lines only
                cv2.putText(annotated_frame, line[:50], 
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                y_pos += 20
        
        return annotated_frame, detection_info
    
    def get_detection_status(self):
        """Return the current detection status"""
        return {
            'fire_detected': self.fire_detected,
            'analysis_in_progress': self.analysis_in_progress,
            'last_analysis_time': self.last_sent_time,
            'analysis_result': self.fire_analysis_results
        }

# Export the class
__all__ = ['FireDetector']
