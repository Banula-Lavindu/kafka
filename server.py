from flask import Flask, Response, render_template, jsonify, request, send_file
import cv2
import numpy as np
from pykafka import KafkaClient, exceptions
import threading
import json
import os
import time
import io
import torch
import random
import sys

# Update the import paths
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Test imports to ensure modules are working correctly
print("Testing detector module imports...")
success = True

try:
    from detectors.base_detector import BaseDetector
    print("✓ BaseDetector import successful")
except ImportError as e:
    print(f"✗ BaseDetector import failed: {e}")
    success = False

try:
    from detectors.line_detector import LineCrossingDetector
    print("✓ LineCrossingDetector import successful")
except ImportError as e:
    print(f"✗ LineCrossingDetector import failed: {e}")
    success = False

try:
    from detectors.zone_detector import ZoneDetector
    print("✓ ZoneDetector import successful")
except ImportError as e:
    print(f"✗ ZoneDetector import failed: {e}")
    success = False

try:
    from detectors.fire_detector import FireDetector
    print("✓ FireDetector import successful")
except ImportError as e:
    print(f"✗ FireDetector import failed: {e}")
    success = False

try:
    from detectors.object_counter import ObjectCounter
    print("✓ ObjectCounter import successful")
except ImportError as e:
    print(f"✗ ObjectCounter import failed: {e}")
    success = False

try:
    from detectors.detector_manager import DetectorManager
    print("✓ DetectorManager import successful")
except ImportError as e:
    print(f"✗ DetectorManager import failed: {e}")
    print("Current sys.path:", sys.path)
    success = False

if not success:
    print("Critical imports failed. Exiting.")
    sys.exit(1)

print("All detector modules imported successfully. Initializing application...")

app = Flask(__name__)
from flask_cors import CORS  # Import CORS for cross-origin requests
CORS(app, resources={r"/*": {"origins": "*"}})  # Configure CORS more permissively

# Kafka Configuration
KAFKA_BROKER = "localhost:9092"
TOPIC = "cctv1"

# Check CUDA availability
cuda_available = torch.cuda.is_available()
device = 'cuda'
print(f"Forcing usage of device: {device}")

# Initialize the detector manager
try:
    # The DetectorManager doesn't accept 'device' parameter
    detector_manager = DetectorManager()
    print("Successfully initialized detector manager")
except Exception as e:
    print(f"Error initializing detector manager: {e}")
    sys.exit(1)

# Dictionary to store camera-specific detector settings
camera_detector_settings = {}

# Dictionary to store detection events
detection_events = {}

# Initialize detection events for each camera
def init_detection_events():
    for cam_id in camera_info:
        detection_events[cam_id] = []

# Function to create a Kafka consumer
def get_kafka_consumer():
    """Create and return a Kafka consumer with error handling."""
    try:
        client = KafkaClient(hosts=KAFKA_BROKER)
        topic = client.topics[TOPIC.encode("utf-8")]
        # Create a consumer that will always start from the latest available offset
        consumer = topic.get_simple_consumer(
            consumer_group=f'flask-server-{int(time.time())}',
            auto_offset_reset=2,  # 2 means start from the latest offset
            reset_offset_on_start=True,
            auto_commit_enable=True,
            fetch_message_max_bytes=1024 * 1024 * 10  # Allow up to 10MB messages
        )
        
        # Ensure we're at the latest offset for all partitions
        if consumer:
            try:
                for partition in consumer._partitions:
                    consumer.seek(0, 2)  # 2 = end
                print("Successfully configured consumer to read from latest offsets")
            except Exception as e:
                print(f"Warning: Could not set consumer offsets: {e}")
        
        return consumer
    except exceptions.KafkaException as e:
        print(f"Error connecting to Kafka: {e}")
        return None

# Initialize Kafka consumer
consumer = get_kafka_consumer()

# Dictionary to store latest frames for each camera
latest_frames = {}
# Dictionary to store detection results
detection_results = {}
# Dictionary to store camera metadata
camera_info = {
    "cam1": {
        "id": "cam1",
        "name": "Front Door",
        "location": "Main Entrance",
        "isOnline": False,
        "lastUpdated": None
    },
    "cam2": {
        "id": "cam2",
        "name": "Back Door",
        "location": "Rear Entrance",
        "isOnline": False,
        "lastUpdated": None
    },
    "cam3": {
        "id": "cam3",
        "name": "Side Entrance",
        "location": "Side Entrance",
        "isOnline": False,
        "lastUpdated": None
    },
    "cam4": {
        "id": "cam4",
        "name": "Back Door (Wide Angle)",
        "location": "Rear Entrance",
        "isOnline": False,
        "lastUpdated": None
    },
    "cam5": {
        "id": "cam5",
        "name": "Side Entrance (Wide Angle)",
        "location": "Side Entrance",
        "isOnline": False,
        "lastUpdated": None
    }
}

# Call initialize function for events
init_detection_events()

# Dictionary to store latest frame timestamps
frame_timestamps = {}

# Function to update detector settings for a camera
def update_camera_detector_settings(cam_id, detector_type, enabled):
    """Update detector settings for a specific camera."""
    if cam_id not in camera_detector_settings:
        camera_detector_settings[cam_id] = {
            'line_detection': True,
            'zone_detection': True,
            'object_counting': True,
            'fire_detection': True
        }
    
    # Map detector name from web UI to internal name
    detector_map = {
        'lineDetection': 'line_detection',
        'zoneDetection': 'zone_detection',
        'objectCounting': 'object_counting',
        'fireDetection': 'fire_detection'
    }
    
    internal_name = detector_map.get(detector_type, detector_type)
    if internal_name in camera_detector_settings[cam_id]:
        camera_detector_settings[cam_id][internal_name] = enabled
        return True
    return False

# Function to add a detection event
def add_detection_event(cam_id, event_type, event_data):
    """Add a detection event for a camera."""
    if cam_id not in detection_events:
        detection_events[cam_id] = []
    
    # Create event object
    event = {
        'timestamp': time.time(),
        'type': event_type,
        **event_data
    }
    
    # Add to events list, limiting to 100 events per camera
    detection_events[cam_id].append(event)
    if len(detection_events[cam_id]) > 100:
        detection_events[cam_id] = detection_events[cam_id][-100:]

# Modified process_frame function to use camera-specific settings
def process_frame_with_settings(frame, cam_name):
    """Process frame with camera-specific detector settings."""
    # Get or create camera settings
    if cam_name not in camera_detector_settings:
        camera_detector_settings[cam_name] = {
            'line_detection': True,
            'zone_detection': True,
            'object_counting': True,
            'fire_detection': True
        }
    
    settings = camera_detector_settings[cam_name]
    
    # Make sure this camera is set up in the detector manager
    if cam_name in camera_info:
        detector_manager.setup_camera(cam_name, camera_info[cam_name]["name"])
    
    # Override global detector settings for this camera
    old_settings = {}
    for detector, enabled in settings.items():
        old_settings[detector] = detector_manager.enabled_detectors[detector]
        detector_manager.toggle_detector(detector, enabled)
    
    # Process the frame with the detector manager
    processed_frame, results = detector_manager.process_frame(frame, cam_name)
    
    # Restore global detector settings
    for detector, enabled in old_settings.items():
        detector_manager.toggle_detector(detector, enabled)
    
    # Check for detection events that need to be recorded
    if cam_name in camera_info and 'detections' in results:
        # Check for line crossing events
        if 'line_crossing' in results['detections'] and 'crossings' in results['detections']['line_crossing']:
            for crossing in results['detections']['line_crossing']['crossings']:
                add_detection_event(cam_name, 'line_crossing', {
                    'object_id': crossing['object_id'],
                    'line_id': crossing['line_id'],
                    'direction': crossing['direction']
                })
        
        # Check for zone events
        if 'zones' in results['detections'] and results['detections']['zones']:
            for zone_id, zone_data in results['detections']['zones'].get('zones', {}).items():
                if zone_data.get('count', 0) > 0:
                    add_detection_event(cam_name, 'zone', {
                        'zone_id': zone_id,
                        'count': zone_data['count'],
                        'objects': zone_data.get('objects', [])
                    })
        
        # Check for fire detection events
        if 'fire' in results['detections'] and results['detections']['fire'].get('fire_detected', False):
            fire_info = results['detections']['fire']
            add_detection_event(cam_name, 'fire', {
                'confidence': fire_info.get('confidence', 0.0),
                'bbox': fire_info.get('bbox', None)
            })
        
        # Check for significant object counts
        if 'counts' in results['detections']:
            counts = results['detections']['counts'].get('counts', {})
            for class_id, count in counts.items():
                if count > 0:
                    class_name = results['detections']['counts'].get('class_names', {}).get(str(class_id), f"Class {class_id}")
                    add_detection_event(cam_name, 'count', {
                        'object_class': class_name,
                        'count': count
                    })
    
    return processed_frame, results

def consume_frames():
    """Continuously consume frames from Kafka and store only the newest ones."""
    global consumer
    reconnect_attempts = 0
    max_reconnect_attempts = 10
    reconnect_delay = 2

    while True:
        if consumer is None:
            if reconnect_attempts >= max_reconnect_attempts:
                print("Maximum reconnection attempts reached. Waiting longer...")
                time.sleep(30)
                reconnect_attempts = 0
            
            print(f"Reconnecting to Kafka (attempt {reconnect_attempts+1})...")
            consumer = get_kafka_consumer()
            
            if consumer is None:
                reconnect_attempts += 1
                time.sleep(reconnect_delay)
                continue
            else:
                print("Successfully reconnected to Kafka")
                reconnect_attempts = 0

        try:
            # Mark all cameras as offline initially in this loop iteration
            current_time = time.time()
            for cam_id in camera_info:
                if cam_id in latest_frames and current_time - camera_info[cam_id].get("lastSeen", 0) > 10:
                    camera_info[cam_id]["isOnline"] = False
                    print(f"Camera {cam_id} marked offline (no recent frames)")

            # Poll for new messages
            message = consumer.consume(block=False)  # Non-blocking to quickly process multiple messages
            
            if message:
                try:
                    # Extract camera name and frame data
                    message_parts = message.value.split(b":", 1)
                    if len(message_parts) != 2:
                        print(f"Invalid message format, skipping: {len(message.value)} bytes")
                        continue
                        
                    cam_name, frame_data = message_parts
                    cam_name = cam_name.decode()

                    # Check if this is a newer frame than what we already have
                    current_timestamp = time.time()
                    if cam_name in frame_timestamps:
                        time_since_last = current_timestamp - frame_timestamps[cam_name]
                        if time_since_last < 0.01:  # Skip if we just processed a frame (within 10ms)
                            continue
                    
                    # Update the timestamp for this camera
                    frame_timestamps[cam_name] = current_timestamp
                    
                    # Debug output
                    print(f"Processing new frame from {cam_name}, size: {len(frame_data)} bytes")

                    # Decode frame
                    frame = np.frombuffer(frame_data, dtype=np.uint8)
                    frame = cv2.imdecode(frame, cv2.IMREAD_COLOR)

                    if frame is not None:
                        # Process with camera-specific settings
                        processed_frame, results = process_frame_with_settings(frame, cam_name)
                        
                        # Store the processed frame and detection results
                        latest_frames[cam_name] = processed_frame
                        detection_results[cam_name] = results
                        
                        # Update camera status
                        if cam_name in camera_info:
                            camera_info[cam_name]["isOnline"] = True
                            camera_info[cam_name]["lastSeen"] = current_timestamp
                            camera_info[cam_name]["lastUpdated"] = json.dumps(
                                {"$date": int(current_timestamp * 1000)}
                            )
                except Exception as e:
                    print(f"Error processing frame: {e}")
            else:
                # When no message is received, check if we need to refresh offsets
                # to ensure we're still at the latest position
                if consumer and random.random() < 0.01:  # 1% chance to refresh offsets
                    try:
                        for partition in consumer.partitions.values():
                            latest_offset = partition.latest_available_offset()
                            consumer.reset_offsets([(partition, latest_offset)])
                    except Exception as e:
                        print(f"Failed to refresh offsets: {e}")
                        
                # Small sleep to prevent CPU overuse
                time.sleep(0.001)
                
        except exceptions.KafkaException as ke:
            print(f"Kafka error in consumer loop: {ke}")
            consumer = None
            time.sleep(reconnect_delay)
        except Exception as e:
            print(f"Unexpected error in consumer loop: {e}")
            consumer = None
            time.sleep(reconnect_delay)

# Start Kafka frame consumer in a separate thread
threading.Thread(target=consume_frames, daemon=True).start()

def generate_mjpeg(cam_name):
    """Generate MJPEG stream for a specific camera."""
    while True:
        if cam_name in latest_frames:
            # Encode the frame as JPEG
            _, jpeg = cv2.imencode('.jpg', latest_frames[cam_name], [cv2.IMWRITE_JPEG_QUALITY, 70])
            frame_bytes = jpeg.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' + 
                   frame_bytes + b'\r\n')
        else:
            # If no frame available, yield offline image
            with open('static/offline.jpg', 'rb') as f:
                offline_bytes = f.read()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(offline_bytes)).encode() + b'\r\n\r\n' + 
                   offline_bytes + b'\r\n')
            
        # Rate limit the stream
        time.sleep(0.01)  # Increase the frame rate

@app.route('/')
def index():
    """Render the HTML page with multiple CCTV feeds."""
    return render_template('index.html', cameras=latest_frames.keys())

@app.route('/video_feed/<cam_name>')
def video_feed(cam_name):
    """Stream video feed for a specific camera."""
    return Response(
        generate_mjpeg(cam_name), 
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
    
@app.route('/frame/<cam_name>')
def get_frame(cam_name):
    """Get a single frame for a specific camera."""
    if cam_name in latest_frames:
        _, jpeg = cv2.imencode('.jpg', latest_frames[cam_name], [cv2.IMWRITE_JPEG_QUALITY, 80])
        return Response(jpeg.tobytes(), mimetype='image/jpeg')
    else:
        return send_file('static/offline.jpg', mimetype='image/jpeg')

@app.route('/detections/<cam_name>')
def get_detections(cam_name):
    """Get detection results for a specific camera in JSON format."""
    if cam_name in detection_results:
        result = detection_results[cam_name]
        detections = []
        
        if hasattr(result, 'boxes') and result.boxes is not None:
            for box in result.boxes:
                detection = {
                    'class': int(box.cls.item()),
                    'class_name': detector_manager.line_detector.class_names[int(box.cls.item())],
                    'confidence': float(box.conf.item()),
                    'bbox': box.xyxy.tolist()[0]
                }
                detections.append(detection)
        
        return jsonify(detections)
    
    return jsonify([])

# API endpoint to get all cameras with simplified information
@app.route('/api/cameras', methods=['GET'])
def get_cameras():
    """Get all available cameras with status information."""
    camera_list = []
    for cam_id, info in camera_info.items():
        is_online = cam_id in latest_frames and info["isOnline"]
        camera_data = {
            "id": cam_id,
            "name": info["name"],
            "location": info["location"],
            "isOnline": is_online,
            "lastUpdated": info["lastUpdated"],
            "imageUrl": f"/frame/{cam_id}" if is_online else "/static/offline.jpg",
            "streamUrl": f"/video_feed/{cam_id}",
            "eventsCount": len(detection_events.get(cam_id, []))
        }
        camera_list.append(camera_data)
    
    return jsonify(camera_list)

# API endpoint to get specific camera information
@app.route('/api/cameras/<cam_id>', methods=['GET'])
def get_camera(cam_id):
    """Get information for a specific camera."""
    if cam_id in camera_info:
        is_online = cam_id in latest_frames and camera_info[cam_id]["isOnline"]
        
        # Get detector settings for this camera
        detector_settings = camera_detector_settings.get(cam_id, {
            'line_detection': True,
            'zone_detection': True,
            'object_counting': True,
            'fire_detection': True
        })
        
        # Get events count
        events_count = len(detection_events.get(cam_id, []))
        
        camera_data = {
            "id": cam_id,
            "name": camera_info[cam_id]["name"],
            "location": camera_info[cam_id]["location"],
            "isOnline": is_online,
            "lastUpdated": camera_info[cam_id]["lastUpdated"],
            "streamUrl": f"/frame/{cam_id}" if is_online else None,
            "detectionSettings": detector_settings,
            "eventsCount": events_count
        }
        return jsonify(camera_data)
    
    return jsonify({"error": "Camera not found"}), 404

# API endpoint to get thumbnail for a camera
@app.route('/thumbnail/<cam_id>')
def get_thumbnail(cam_id):
    """Get a thumbnail image for a specific camera."""
    if cam_id in latest_frames:
        _, jpeg = cv2.imencode('.jpg', latest_frames[cam_id], [cv2.IMWRITE_JPEG_QUALITY, 70])
        return Response(jpeg.tobytes(), mimetype='image/jpeg', headers={
            'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
            'Expires': '0'
        })
    else:
        return send_file('static/offline.jpg', mimetype='image/jpeg', as_attachment=False)

# API route to get detection events for a camera
@app.route('/api/camera/<cam_id>/events')
def get_camera_events(cam_id):
    """Get detection events for a specific camera."""
    if cam_id in detection_events:
        return jsonify(detection_events[cam_id])
    return jsonify([])

# API route to update detector settings for a camera
@app.route('/api/camera/<cam_id>/detection', methods=['POST'])
def update_camera_detection(cam_id):
    """Update detection settings for a specific camera."""
    if cam_id not in camera_info:
        return jsonify({"error": "Camera not found"}), 404
    
    data = request.json
    if not data or 'detector' not in data or 'enabled' not in data:
        return jsonify({"error": "Invalid request data"}), 400
    
    detector_type = data['detector']
    enabled = bool(data['enabled'])
    
    success = update_camera_detector_settings(cam_id, detector_type, enabled)
    
    if success:
        return jsonify({
            "status": "success",
            "camera": cam_id,
            "detector": detector_type,
            "enabled": enabled
        })
    else:
        return jsonify({"error": "Invalid detector type"}), 400

# Create static folder for offline image if it doesn't exist
if not os.path.exists('static'):
    os.makedirs('static')
    
# Create an offline image if it doesn't exist
if not os.path.exists('static/offline.jpg'):
    offline_img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(offline_img, "Camera Offline", (150, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imwrite('static/offline.jpg', offline_img)

if __name__ == "__main__":
    # Get the local IP for better network visibility
    import socket
    def get_local_ip():
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
            return local_ip
        except:
            return "127.0.0.1"
    
    local_ip = get_local_ip()
    print(f"Server running at: http://{local_ip}:5000")
    print(f"Using {'CUDA' if cuda_available else 'CPU'} for YOLO inference")
    
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)

