from django.apps import AppConfig
# import threading

class InoutcameraAppConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "INOUTCAMERA_APP"

    # def ready(self):
    #         from .camera_service import start_background_camera

    #         # Prevent duplicate threads during autoreload
    #         import os
    #         if os.environ.get("RUN_MAIN") != "true":
    #             return
    #         thread = threading.Thread(target=start_background_camera, daemon=True)
    #         thread.start()