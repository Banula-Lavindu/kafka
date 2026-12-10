"""
Detection module initialization.
"""

# Simply declare what should be available without importing
# This avoids circular imports while still allowing proper reference

__all__ = [
    'BaseDetector',
    'LineCrossingDetector', 
    'ZoneDetector', 
    'FireDetector', 
    'ObjectCounter',
    'DetectorManager'
]

# Make minimal imports needed for package initialization
try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: The 'ultralytics' package is not installed.")
    print("Please install it using: pip install ultralytics")
    print("Then run this script again.")
    import sys
    sys.exit(1)

# Do not import detector classes here to avoid circular imports
