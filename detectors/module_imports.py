"""
Explicit module to handle importing all detector components.
Use this module to import all detector components when needed.
"""
import sys
import os
import importlib.util

# Helper function to import a module from a file path
def import_module_from_file(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None:
        print(f"Could not find module: {module_name} at {file_path}")
        return None
    
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        print(f"Successfully imported: {module_name}")
        return module
    except Exception as e:
        print(f"Error loading {module_name}: {e}")
        return None

# Current directory where detectors are located
detectors_dir = os.path.dirname(os.path.abspath(__file__))

# Import modules in the correct order to avoid circular dependencies
base_detector_module = import_module_from_file(
    "base_detector_module", 
    os.path.join(detectors_dir, "base_detector.py")
)

line_detector_module = import_module_from_file(
    "line_detector_module", 
    os.path.join(detectors_dir, "line_detector.py")
)

zone_detector_module = import_module_from_file(
    "zone_detector_module", 
    os.path.join(detectors_dir, "zone_detector.py")
)

fire_detector_module = import_module_from_file(
    "fire_detector_module", 
    os.path.join(detectors_dir, "fire_detector.py")
)

object_counter_module = import_module_from_file(
    "object_counter_module", 
    os.path.join(detectors_dir, "object_counter.py")
)

detector_manager_module = import_module_from_file(
    "detector_manager_module", 
    os.path.join(detectors_dir, "detector_manager.py")
)

# Now expose the classes
if base_detector_module:
    BaseDetector = base_detector_module.BaseDetector
else:
    BaseDetector = None

if line_detector_module:
    LineCrossingDetector = line_detector_module.LineCrossingDetector
else:
    LineCrossingDetector = None
    
if zone_detector_module:
    ZoneDetector = zone_detector_module.ZoneDetector
else:
    ZoneDetector = None
    
if fire_detector_module:
    FireDetector = fire_detector_module.FireDetector
else:
    FireDetector = None
    
if object_counter_module:
    ObjectCounter = object_counter_module.ObjectCounter
else: 
    ObjectCounter = None
    
if detector_manager_module:
    DetectorManager = detector_manager_module.DetectorManager
else:
    DetectorManager = None

# List of successfully imported classes for verification
imported_classes = []
if BaseDetector: imported_classes.append("BaseDetector")
if LineCrossingDetector: imported_classes.append("LineCrossingDetector")
if ZoneDetector: imported_classes.append("ZoneDetector")
if FireDetector: imported_classes.append("FireDetector")
if ObjectCounter: imported_classes.append("ObjectCounter")
if DetectorManager: imported_classes.append("DetectorManager")

print(f"Successfully imported detector classes: {', '.join(imported_classes)}")

# Define what should be exported
__all__ = [
    'BaseDetector',
    'LineCrossingDetector',
    'ZoneDetector',
    'FireDetector',
    'ObjectCounter',
    'DetectorManager'
]
