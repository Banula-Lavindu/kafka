import os

required_files = [
    "detectors/__init__.py",
    "detectors/base_detector.py",
    "detectors/detector_manager.py",
    "detectors/fire_detector.py",
    "detectors/line_detector.py",
    "detectors/object_counter.py",
    "detectors/zone_detector.py"
]

BASE_PATH = os.path.dirname(os.path.abspath(__file__))

print(f"Checking files in {BASE_PATH}")
print("-" * 50)

all_ok = True
for file in required_files:
    file_path = os.path.join(BASE_PATH, file)
    if os.path.exists(file_path):
        print(f"✅ Found: {file}")
    else:
        print(f"❌ Missing: {file}")
        all_ok = False

print("-" * 50)
if all_ok:
    print("All detector files are in the correct location!")
else:
    print("Some detector files are missing or in the wrong location.")
    print("Please make sure all files are in the correct directories.")
