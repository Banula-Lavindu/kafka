"""
Test script to directly import each detector class and verify they work.
This helps diagnose import issues.
"""
import os
import sys

# Add the current directory to the path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

print("Python version:", sys.version)
print("Current directory:", os.getcwd())
print("Python path:", sys.path)
print()

# Try individual imports - this helps locate specific issues
modules_to_test = [
    {"name": "BaseDetector", "path": "detectors.base_detector", "class": "BaseDetector"},
    {"name": "LineCrossingDetector", "path": "detectors.line_detector", "class": "LineCrossingDetector"},
    {"name": "ZoneDetector", "path": "detectors.zone_detector", "class": "ZoneDetector"},
    {"name": "FireDetector", "path": "detectors.fire_detector", "class": "FireDetector"},
    {"name": "ObjectCounter", "path": "detectors.object_counter", "class": "ObjectCounter"},
    {"name": "DetectorManager", "path": "detectors.detector_manager", "class": "DetectorManager"}
]

# Test each import individually
for module in modules_to_test:
    try:
        print(f"Testing import for {module['name']}...", end="")
        # Use importlib for more flexible importing
        import importlib
        module_obj = importlib.import_module(module["path"])
        class_obj = getattr(module_obj, module["class"])
        print(f" ✓ Success! {class_obj}")
    except Exception as e:
        print(f" ✗ Failed: {e}")

print("\nTesting detector manager initialization...")
try:
    from detectors.detector_manager import DetectorManager
    manager = DetectorManager()
    print("✓ DetectorManager successfully instantiated!")
except Exception as e:
    print(f"✗ Failed to instantiate DetectorManager: {e}")

print("\nAll tests completed.")
