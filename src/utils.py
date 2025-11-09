# src/utils.py
import os
import numpy as np
from PIL import Image
import datetime
import json

# Optional: PiCamera
try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
except ImportError:
    PICAMERA_AVAILABLE = False


def ensure_dir(path):
    """Create directory if it doesn't exist."""
    if not os.path.exists(path):
        os.makedirs(path)


def load_and_preprocess_image(image_path, target_size=(128, 128)):
    """Load image, resize, normalize for CNN input."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0).astype(np.float32)


def capture_image(save_path="captured_image.jpg", resolution=(640, 480)):
    """Capture an image using PiCamera2 if available."""
    if not PICAMERA_AVAILABLE:
        raise RuntimeError("PiCamera2 not available. Install with `sudo apt install python3-picamera2`.")

    picam2 = Picamera2()
    picam2.configure(picam2.create_still_configuration(main={"size": resolution}))
    picam2.start()
    picam2.capture_file(save_path)
    picam2.stop()
    return save_path


def save_prediction_log(image_path, prediction, log_dir="logs"):
    """Save prediction results with timestamp into JSON."""
    ensure_dir(log_dir)
    log_file = os.path.join(log_dir, "predictions.json")

    entry = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image": os.path.basename(image_path),
        "prediction_mm": float(prediction)
    }

    data = []
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []

    data.append(entry)
    with open(log_file, "w") as f:
        json.dump(data, f, indent=4)


def format_prediction(pred_value, decimals=3):
    """Format the output for display."""
    return f"{round(pred_value, decimals)} mm"


def is_valid_image(file_path):
    """Check if a file is a valid image."""
    valid_exts = (".jpg", ".jpeg", ".png")
    return os.path.isfile(file_path) and file_path.lower().endswith(valid_exts)
