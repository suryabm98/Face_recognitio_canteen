import os
import threading
import webbrowser
from django.core.management import execute_from_command_line

def open_browser():
    """Open your preferred URL after a short delay"""
    import time
    time.sleep(6)  # wait for Django to start
    webbrowser.open_new("http://127.0.0.1:8000/Intime_Camera/")  # 🔹 change this to your desired path

if __name__ == "__main__":
    threading.Thread(target=open_browser).start()
    os.system("python manage.py runserver")
