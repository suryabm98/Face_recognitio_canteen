# camera_service.py

import threading
from .models import CameraConfiguration
from .views import _capture_worker, _processing_worker, _stop_flags
from .debug import log

FILE = "camera_service.py"

def start_background_camera():
    """Start CCTV-style background camera once at server startup."""
    log("[CCTV] Initializing background camera service...")

    cam = CameraConfiguration.objects.first()
    if not cam:
        log("[CCTV] No camera in database.")
        return

    if not cam.stream_url or cam.stream_url.strip() in ["", "0", None]:
        log("[CCTV] No valid stream URL.")
        return

    stop_flag = {"stop": False}
    _stop_flags["cctv"] = stop_flag

    log(f"[CCTV] Starting camera: {cam.stream_url}")

    threading.Thread(
        target=_capture_worker,
        args=(cam.stream_url, {}, stop_flag),
        daemon=True
    ).start()

    threading.Thread(
        target=_processing_worker,
        args=(cam, stop_flag),
        daemon=True
    ).start()

    log("[CCTV] Background camera is now running continuously.")

