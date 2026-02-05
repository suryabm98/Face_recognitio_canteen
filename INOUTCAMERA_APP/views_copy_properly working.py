


# 02-01-2026(Friday)

'''............................................START MODEL PACKAGES & LIBRARIES............................................ '''                                    
# Face Recognition & Detection Project

import cv2
import json
import time
import torch
import numpy as np
from PIL import Image
from datetime import timedelta
from django.shortcuts import render
from django.http import JsonResponse, StreamingHttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
from ultralytics import YOLO
from .models import VwEmployeeInfo, CameraConfiguration, Attendance,Embeding_Employee
import threading
from collections import deque
from django.utils import timezone
import pytz
import platform
import os
import pickle

# ---------------------------------------------------------------------------------------------------
#                                     Global Model Initialization
# ---------------------------------------------------------------------------------------------------


marked_employees = set()
print(marked_employees)
latest_frame = None
_frame_buffer = deque(maxlen=1)
_processed_frame = {"frame": None}
_stop_flags = {}
IST = pytz.timezone("Asia/Kolkata")  


ALERT_COOLDOWN_SECONDS = 10
alert_tracker = {}  # {emp_id: last_alert_time}
# ---------------------------------------------------------------------------------------------------------------------------
#                                        Global Runtime State & Constants
# ---------------------------------------------------------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device("cuda")
print(f"[INFO] Using device: {device}")

# ---------------------------------------------------------------------------------------------------------------------------
#                                        AI Model Loading (YOLO / FaceNet / PAD)
# ---------------------------------------------------------------------------------------------------------------------------

yolo_model = YOLO(settings.YOLO_MODEL_PATH)
helmet_yolo = YOLO("best.pt")
# ---------------------------------------------------------------------------------------------------------------------------
#                                        Load Face Recognition Model
# ---------------------------------------------------------------------------------------------------------------------------


face_model = InceptionResnetV1(pretrained=None).eval().to(device)
state_dict = torch.load(settings.FACE_MODEL_PATH, map_location=device)
face_model.load_state_dict(state_dict, strict=False)


# ---------------------------------------------------------------------------------------------------------------------------
#                                        Preprocessing Transform
# ---------------------------------------------------------------------------------------------------------------------------


face_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])


# ---------------------------------------------------------------------------------------------------------------------------
#                                        FACE EMBEDDING EXTRACTION
# ---------------------------------------------------------------------------------------------------------------------------

def extract_embedding(face_image):
    """Generate normalized face embedding vector."""
    with torch.no_grad():
        tensor = face_transform(face_image).unsqueeze(0).to(device).float()
        emb = face_model(tensor).cpu().numpy().flatten()
        return emb / np.linalg.norm(emb)

# ---------------------------------------------------------------------------------------------------------------------------
#                                        COSINE SIMILARITY CALCULATION
# ---------------------------------------------------------------------------------------------------------------------------


def cosine_similarity(emb1, emb2):
    """Compute cosine similarity between two embeddings."""
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))


# ---------------------------------------------------------------------------------------------------------------------------
#                                        EMPLOYEE FACE MATCHING & RECOGNITION
# ---------------------------------------------------------------------------------------------------------------------------

def recognize_face(face_embedding, threshold=0.65):
    best_match, best_sim = None, 0.0
    for emp in VwEmployeeInfo.objects.filter(face_embedding__isnull=False):
        emp_emb = emp.get_embedding()
        sim = cosine_similarity(face_embedding, emp_emb)
        if sim > best_sim:
            best_match, best_sim = emp, sim

    return (best_match, best_sim) if best_sim >= threshold else (None, best_sim)


# ---------------------------------------------------------------------------------------------------------------------------
#                                        HELMET DETECTION (ON FACE CROP)
# ---------------------------------------------------------------------------------------------------------------------------

def detect_helmet(face_rgb):
    results = helmet_yolo(face_rgb, conf=0.5, verbose=False)
    for r in results:
        if r.boxes and len(r.boxes) > 0:
            return True
    return False


# ---------------------------------------------------------------------------------------------------------------------------
#                                        ALERT SYSTEM (BEEP)
# ---------------------------------------------------------------------------------------------------------------------------

def beep_alert():
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(1200, 500)
        else:
            os.system("beep -f 1200 -l 500")
    except Exception as e:
        print("[WARN] Beep failed:", e)

def trigger_alert(emp_id, emp_name):
    now = time.time()
    last_time = alert_tracker.get(emp_id, 0)

    if now - last_time >= ALERT_COOLDOWN_SECONDS:
        print(f"[ALERT] {emp_name} NOT wearing helmet!")
        threading.Thread(target=beep_alert, daemon=True).start()
        alert_tracker[emp_id] = now

# ---------------------------------------------------------------------------------------------------
#                                   INDEX PAGE – IN TIME CAMERA SELECTION VIEW
# ---------------------------------------------------------------------------------------------------


def index_Intime_Camera(request):
    cameras = CameraConfiguration.objects.values_list('instance_url', flat=True)
    print(f"[DEBUG] Cameras List: {(cameras)}")
    return render(request, 'APPS/CameraIn.html', {'cameras': cameras})


# ---------------------------------------------------------------------------------------------------
#                                       STREAMING RESPONSE – IN TIME CAMERA FEED
# ---------------------------------------------------------------------------------------------------


def In_time_video_feed(request):
    base_url = request.get_host()
    print(f"[DEBUG] Project Base URL: {base_url}")
    return StreamingHttpResponse(gen_frames(base_url),content_type='multipart/x-mixed-replace; boundary=frame')



# ---------------------------------------------------------------------------------------------------
#                                       FRAME GENERATOR – CAMERA PIPELINE INITIALIZER
# ---------------------------------------------------------------------------------------------------



@csrf_exempt
def gen_frames(base_url):
    try:
        camera_config = CameraConfiguration.objects.get(instance_url=base_url)
    except CameraConfiguration.DoesNotExist:
        print(f"[ERROR] No camera configuration for URL: {base_url}")
        return

    cap_options = {}

    # create a stop flag per camera (allows safe shutdown if needed)
    stop_flag = {"stop": False}
    _stop_flags[camera_config.id] = stop_flag

    # start capture worker thread and processing worker
    capture_t = threading.Thread(target=_capture_worker, args=(camera_config.stream_url, cap_options, stop_flag), daemon=True)
    process_t = threading.Thread(target=_processing_worker, args=(camera_config, stop_flag), daemon=True)
    capture_t.start()
    process_t.start()

    print("[INFO] Camera feed started (optimized pipeline)...")

    try:
        # streaming loop: send latest processed frames
        while True:
            frame = _processed_frame.get("frame", None)
            if frame is None:
                time.sleep(0.01)
                continue

            # encode and yield (640x480 JPEG)
            _, buffer = cv2.imencode(".jpg", frame)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            # small sleep to avoid hogging CPU (tweak as needed)
            time.sleep(0.01)

    finally:
        stop_flag["stop"] = True
        _frame_buffer.clear()
        _processed_frame["frame"] = None
        print("[INFO] Camera feed closed (pipeline stopped).")


# ---------------------------------------------------------------------------------------------------
#                                   CAPTURE WORKER – RAW FRAME READER THREAD
# ---------------------------------------------------------------------------------------------------


def _capture_worker(stream_url, cap_options, stop_flag):

    if not stream_url or stream_url.strip() in ["", "0", None]:
        print(f"[CAPTURE WORKER] BLOCKED: Invalid stream_url → '{stream_url}'")
        return
    
    cap = cv2.VideoCapture(stream_url)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    for k, v in cap_options.items():
        try:
            cap.set(k, v)
        except Exception:
            pass

    if not cap.isOpened():
        print("[ERROR] capture_worker: Unable to open camera stream.")
        return
    
    while not stop_flag["stop"]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        _frame_buffer.append(frame)
        time.sleep(0.001)

    cap.release()


# ---------------------------------------------------------------------------------------------------
#                                   PROCESSING WORKER – PERSON DETECTION + ROI ANALYSIS
# ---------------------------------------------------------------------------------------------------




def _processing_worker(camera_config, stop_flag):
    global _frame_buffer, _processed_frame
    local_yolo = yolo_model
    # local_face_model = face_model

    max_faces_per_frame = 2
    while not stop_flag["stop"]:
        if not _frame_buffer:
            time.sleep(0.005)
            continue

        frame = _frame_buffer[-1].copy()  
        try:
            frame_resized = cv2.resize(frame, (640, 480))
        except Exception:
            frame_resized = frame
        img_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        try:
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            results = local_yolo.predict(img_rgb, conf=0.25, imgsz=640, device=device_str,half=False, verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes else []
        except Exception as e:
            print("[WARN] YOLO inference failed:", e)
            boxes = []
        roi = {
            "x1": camera_config.roi_x,
            "y1": camera_config.roi_y,
            "x2": camera_config.roi_width,
            "y2": camera_config.roi_height,
        }
        try:
            orig_w, orig_h = 1000.0, 800.0
            scale_x = frame_resized.shape[1] / orig_w
            scale_y = frame_resized.shape[0] / orig_h
            rx1 = int(roi["x1"] * scale_x)
            ry1 = int(roi["y1"] * scale_y)
            rx2 = int(roi["x2"] * scale_x)
            ry2 = int(roi["y2"] * scale_y)
            cv2.rectangle(frame_resized, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
            cv2.putText(frame_resized, "ROI", (rx1, ry1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        except Exception:
            pass
        face_count = 0
        for box in boxes:
            if face_count >= max_faces_per_frame:
                break
            try:
                x1, y1, x2, y2 = map(int, box[:4])
            except Exception:
                continue
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            try:
                if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                    continue
            except Exception:
                pass
            face_crop = img_rgb[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue
            try:
                face_pil = Image.fromarray(face_crop)
                emb = extract_embedding(face_pil)
                match, conf = recognize_face(emb)

                if match:
                    helmet_on = detect_helmet(face_crop)

                    if not helmet_on:
                        trigger_alert(match.employee_id, match.name)

                    threading.Thread(target=update_attendance, args=(match.employee_id, camera_config, match), daemon=True).start()
                    color, label = (0, 180, 0), f"{match.name} {conf * 100:.1f}%"
                else:
                    color, label = (200, 200, 200), "Unknown"
                
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame_resized, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                face_count += 1

            except Exception as e:
                print(f"[WARN] Face processing error: {e}")
                continue

        _processed_frame["frame"] = frame_resized
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        time.sleep(0.005)


# ---------------------------------------------------------------------------------------------------
#                               IN/OUT ATTENDANCE RECORDING ENGINE
# ---------------------------------------------------------------------------------------------------

def update_attendance(emp_id, camera_config, emp_obj, cooldown_minutes=0):

    if not camera_config.stream_url or camera_config.stream_url.strip() in ["", "0", None]:
        print(f"[ATTENDANCE] Blocked: Camera {camera_config.id} has NO valid stream URL → No attendance recorded.")
        return
    
    now = timezone.now().astimezone(IST)
    att_time = now.strftime("%Y-%m-%d %H:%M:%S")
    status = camera_config.inorout

    last_entry = Attendance.objects.filter(employee_id=emp_id,inorout=status).order_by("-created_at").first()

    if last_entry:
        last_ts = last_entry.updated_at

        if last_ts.tzinfo is None:
            last_ts = IST.localize(last_ts)
        else:
            last_ts = last_ts.astimezone(IST)

        print(f"[DEBUG] last_ts (IST): {last_ts} | now (IST): {now}")

        if now - last_ts < timedelta(minutes=cooldown_minutes):
            print(f"[INFO] Skipping duplicate for {emp_obj.name}")
            return

    # Save IST time
    Attendance.objects.create(
        employee_id=emp_id,
        camera_configuration_id=camera_config.id,
        inorout=status,
        att_time=now.strftime("%Y-%m-%d %H:%M:%S"),
        updated_at=att_time
    )
    print("the value of updated_at:",att_time)
    
    if emp_obj.id not in marked_employees:
        emp_name = getattr(emp_obj, 'name', f"ID-{emp_obj.employee_id}")
        print(f"[INFO] Attendance marked for {emp_name} at {now.strftime('%I:%M:%S %p')}")
        marked_employees.add(emp_obj.id)

    print("Saved IST Time:", now)

# ---------------------------------------------------------------------------------------------------
#                                      Registering Photos
# ---------------------------------------------------------------------------------------------------


def upload_face_embedding(request):
    if request.method == "GET":
        return render(request, "APPS/Faceuploadedpage.html")

    # POST logic (unchanged)
    face_image = request.FILES["face_image"]
    img = Image.open(face_image).convert("RGB")
    img_np = np.array(img)

    results = yolo_model.predict(img_np, conf=0.5, imgsz=640, verbose=False)
    box = results[0].boxes.xyxy[0].cpu().numpy()

    x1, y1, x2, y2 = map(int, box)
    face_crop = img_np[y1:y2, x1:x2]
    face_pil = Image.fromarray(face_crop)

    embedding = extract_embedding(face_pil)
    embedding_bin = pickle.dumps(embedding)

    Embeding_Employee.objects.create(face_embeding=embedding_bin)

    # return JsonResponse({"status": "ok", "message": "Face embedding stored"})
    return render(request, "APPS/Faceuploadedpage.html")


# ---------------------------------------------------------------------------------------------------
#                                       ROI Adjustment Controls
# ---------------------------------------------------------------------------------------------------

@csrf_exempt
def handle_action(request):
    """Handle camera ROI movement commands."""
    if request.method != "POST":
        return JsonResponse({'error': 'Invalid request'}, status=400)

    data = json.loads(request.body)
    command = data.get('command')
    print(f"[INFO] Command received: {command}")

    move_step = 10
    camera_configs = CameraConfiguration.objects.filter(name="MG1_In").values(
    "roi_x", "roi_y", "roi_width", "roi_height" )

    print(f"The value of will getting received from:{camera_configs}")

    for config in camera_configs:
        roi = {
        "x1": config["roi_x"],
        "y1": config["roi_y"],
        "x2": config["roi_width"],
        "y2": config["roi_height"],
    }
   
    if command == 'up':
        roi["y1"] -= move_step
        roi["y1"]-= move_step
    elif command == 'down':
        roi["y1"] += move_step
        roi["y1"] += move_step
    elif command == 'left':
        roi["x1"] -= move_step
        roi["x2"] -= move_step         
    elif command == 'right':
         roi["x1"]+= move_step
         roi["x2"]+= move_step
    elif command == 'quit':
        print("[INFO] Quit command received")

    return JsonResponse({'status': 'ok'})




# 31-12-2025(Proper working code commented due to check alert)
# ............................................START MODEL PACKAGES & LIBRARIES............................................                                  
# Face Recognition & Detection Project

import cv2
import json
import time
import torch
import numpy as np
from PIL import Image
from datetime import timedelta
from django.shortcuts import render
from django.http import JsonResponse, StreamingHttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
from ultralytics import YOLO
from .models import VwEmployeeInfo, CameraConfiguration, Attendance
import threading
from collections import deque
from django.utils import timezone
import pytz

# ---------------------------------------------------------------------------------------------------
#                                     Global Model Initialization
# ---------------------------------------------------------------------------------------------------


marked_employees = set()
print(marked_employees)
latest_frame = None
_frame_buffer = deque(maxlen=1)
_processed_frame = {"frame": None}
_stop_flags = {}
IST = pytz.timezone("Asia/Kolkata")  

# ---------------------------------------------------------------------------------------------------------------------------
#                                        Global Runtime State & Constants
# ---------------------------------------------------------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device("cuda")
print(f"[INFO] Using device: {device}")

# ---------------------------------------------------------------------------------------------------------------------------
#                                        AI Model Loading (YOLO / FaceNet / PAD)
# ---------------------------------------------------------------------------------------------------------------------------

yolo_model = YOLO(settings.YOLO_MODEL_PATH)

# ---------------------------------------------------------------------------------------------------------------------------
#                                        Load Face Recognition Model
# ---------------------------------------------------------------------------------------------------------------------------


face_model = InceptionResnetV1(pretrained=None).eval().to(device)
state_dict = torch.load(settings.FACE_MODEL_PATH, map_location=device)
face_model.load_state_dict(state_dict, strict=False)


# ---------------------------------------------------------------------------------------------------------------------------
#                                        Preprocessing Transform
# ---------------------------------------------------------------------------------------------------------------------------


face_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])


# ---------------------------------------------------------------------------------------------------------------------------
#                                        FACE EMBEDDING EXTRACTION
# ---------------------------------------------------------------------------------------------------------------------------

def extract_embedding(face_image):
    """Generate normalized face embedding vector."""
    with torch.no_grad():
        tensor = face_transform(face_image).unsqueeze(0).to(device).float()
        # if next(face_model.parameters()).dtype == torch.float16:
        #     # tensor = tensor.half()
        emb = face_model(tensor).cpu().numpy().flatten()
        return emb / np.linalg.norm(emb)

# ---------------------------------------------------------------------------------------------------------------------------
#                                        COSINE SIMILARITY CALCULATION
# ---------------------------------------------------------------------------------------------------------------------------


def cosine_similarity(emb1, emb2):
    """Compute cosine similarity between two embeddings."""
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))


# ---------------------------------------------------------------------------------------------------------------------------
#                                        EMPLOYEE FACE MATCHING & RECOGNITION
# ---------------------------------------------------------------------------------------------------------------------------

def recognize_face(face_embedding, threshold=0.65):
    best_match, best_sim = None, 0.0
    for emp in VwEmployeeInfo.objects.filter(face_embedding__isnull=False):
        emp_emb = emp.get_embedding()
        sim = cosine_similarity(face_embedding, emp_emb)
        if sim > best_sim:
            best_match, best_sim = emp, sim

    return (best_match, best_sim) if best_sim >= threshold else (None, best_sim)


# ---------------------------------------------------------------------------------------------------
#                                   INDEX PAGE – IN TIME CAMERA SELECTION VIEW
# ---------------------------------------------------------------------------------------------------


def index_Intime_Camera(request):
    cameras = CameraConfiguration.objects.values_list('instance_url', flat=True)
    print(f"[DEBUG] Cameras List: {(cameras)}")
    return render(request, 'APPS/CameraIn.html', {'cameras': cameras})


# ---------------------------------------------------------------------------------------------------
#                                       STREAMING RESPONSE – IN TIME CAMERA FEED
# ---------------------------------------------------------------------------------------------------


def In_time_video_feed(request):
    base_url = request.get_host()
    print(f"[DEBUG] Project Base URL: {base_url}")
    return StreamingHttpResponse(gen_frames(base_url),content_type='multipart/x-mixed-replace; boundary=frame')



# ---------------------------------------------------------------------------------------------------
#                                       FRAME GENERATOR – CAMERA PIPELINE INITIALIZER
# ---------------------------------------------------------------------------------------------------



@csrf_exempt
def gen_frames(base_url):
    try:
        camera_config = CameraConfiguration.objects.get(instance_url=base_url)
    except CameraConfiguration.DoesNotExist:
        print(f"[ERROR] No camera configuration for URL: {base_url}")
        return

    cap_options = {}

    # create a stop flag per camera (allows safe shutdown if needed)
    stop_flag = {"stop": False}
    _stop_flags[camera_config.id] = stop_flag

    # start capture worker thread and processing worker
    capture_t = threading.Thread(target=_capture_worker, args=(camera_config.stream_url, cap_options, stop_flag), daemon=True)
    process_t = threading.Thread(target=_processing_worker, args=(camera_config, stop_flag), daemon=True)
    capture_t.start()
    process_t.start()

    print("[INFO] Camera feed started (optimized pipeline)...")

    try:
        # streaming loop: send latest processed frames
        while True:
            frame = _processed_frame.get("frame", None)
            if frame is None:
                time.sleep(0.01)
                continue

            # encode and yield (640x480 JPEG)
            _, buffer = cv2.imencode(".jpg", frame)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            # small sleep to avoid hogging CPU (tweak as needed)
            time.sleep(0.01)

    finally:
        stop_flag["stop"] = True
        _frame_buffer.clear()
        _processed_frame["frame"] = None
        print("[INFO] Camera feed closed (pipeline stopped).")


# ---------------------------------------------------------------------------------------------------
#                                   CAPTURE WORKER – RAW FRAME READER THREAD
# ---------------------------------------------------------------------------------------------------


def _capture_worker(stream_url, cap_options, stop_flag):

    if not stream_url or stream_url.strip() in ["", "0", None]:
        print(f"[CAPTURE WORKER] BLOCKED: Invalid stream_url → '{stream_url}'")
        return
    
    cap = cv2.VideoCapture(stream_url)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    for k, v in cap_options.items():
        try:
            cap.set(k, v)
        except Exception:
            pass

    if not cap.isOpened():
        print("[ERROR] capture_worker: Unable to open camera stream.")
        return
    
    while not stop_flag["stop"]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        _frame_buffer.append(frame)
        time.sleep(0.001)

    cap.release()


# ---------------------------------------------------------------------------------------------------
#                                   PROCESSING WORKER – PERSON DETECTION + ROI ANALYSIS
# ---------------------------------------------------------------------------------------------------




def _processing_worker(camera_config, stop_flag):
    global _frame_buffer, _processed_frame
    local_yolo = yolo_model
    # local_face_model = face_model

    max_faces_per_frame = 2
    while not stop_flag["stop"]:
        if not _frame_buffer:
            time.sleep(0.005)
            continue

        frame = _frame_buffer[-1].copy()  
        try:
            frame_resized = cv2.resize(frame, (640, 480))
        except Exception:
            frame_resized = frame
        img_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        try:
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            results = local_yolo.predict(img_rgb, conf=0.25, imgsz=640, device=device_str,half=False, verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes else []
        except Exception as e:
            print("[WARN] YOLO inference failed:", e)
            boxes = []
        roi = {
            "x1": camera_config.roi_x,
            "y1": camera_config.roi_y,
            "x2": camera_config.roi_width,
            "y2": camera_config.roi_height,
        }
        try:
            orig_w, orig_h = 1000.0, 800.0
            scale_x = frame_resized.shape[1] / orig_w
            scale_y = frame_resized.shape[0] / orig_h
            rx1 = int(roi["x1"] * scale_x)
            ry1 = int(roi["y1"] * scale_y)
            rx2 = int(roi["x2"] * scale_x)
            ry2 = int(roi["y2"] * scale_y)
            cv2.rectangle(frame_resized, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
            cv2.putText(frame_resized, "ROI", (rx1, ry1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        except Exception:
            pass
        face_count = 0
        for box in boxes:
            if face_count >= max_faces_per_frame:
                break
            try:
                x1, y1, x2, y2 = map(int, box[:4])
            except Exception:
                continue
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            try:
                if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                    continue
            except Exception:
                pass
            face_crop = img_rgb[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue
            try:
                face_pil = Image.fromarray(face_crop)
                emb = extract_embedding(face_pil)
                match, conf = recognize_face(emb)

                if match:
                    threading.Thread(target=update_attendance, args=(match.employee_id, camera_config, match), daemon=True).start()
                    color, label = (0, 180, 0), f"{match.name} {conf * 100:.1f}%"
                else:
                    color, label = (200, 200, 200), "Unknown"
                
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame_resized, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                face_count += 1

            except Exception as e:
                print(f"[WARN] Face processing error: {e}")
                continue

        _processed_frame["frame"] = frame_resized
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        time.sleep(0.005)


# ---------------------------------------------------------------------------------------------------
#                               IN/OUT ATTENDANCE RECORDING ENGINE
# ---------------------------------------------------------------------------------------------------

def update_attendance(emp_id, camera_config, emp_obj, cooldown_minutes=0):

    if not camera_config.stream_url or camera_config.stream_url.strip() in ["", "0", None]:
        print(f"[ATTENDANCE] Blocked: Camera {camera_config.id} has NO valid stream URL → No attendance recorded.")
        return
    
    now = timezone.now().astimezone(IST)
    att_time = now.strftime("%Y-%m-%d %H:%M:%S")
    status = camera_config.inorout

    last_entry = Attendance.objects.filter(employee_id=emp_id,inorout=status).order_by("-created_at").first()

    if last_entry:
        last_ts = last_entry.updated_at

        if last_ts.tzinfo is None:
            last_ts = IST.localize(last_ts)
        else:
            last_ts = last_ts.astimezone(IST)

        print(f"[DEBUG] last_ts (IST): {last_ts} | now (IST): {now}")

        if now - last_ts < timedelta(minutes=cooldown_minutes):
            print(f"[INFO] Skipping duplicate for {emp_obj.name}")
            return

    # Save IST time
    Attendance.objects.create(
        employee_id=emp_id,
        camera_configuration_id=camera_config.id,
        inorout=status,
        att_time=now.strftime("%Y-%m-%d %H:%M:%S"),
        updated_at=att_time
    )
    print("the value of updated_at:",att_time)
    
    if emp_obj.id not in marked_employees:
        emp_name = getattr(emp_obj, 'name', f"ID-{emp_obj.employee_id}")
        print(f"[INFO] Attendance marked for {emp_name} at {now.strftime('%I:%M:%S %p')}")
        marked_employees.add(emp_obj.id)

    print("Saved IST Time:", now)


# ---------------------------------------------------------------------------------------------------
#                                       ROI Adjustment Controls
# ---------------------------------------------------------------------------------------------------

@csrf_exempt
def handle_action(request):
    """Handle camera ROI movement commands."""
    if request.method != "POST":
        return JsonResponse({'error': 'Invalid request'}, status=400)

    data = json.loads(request.body)
    command = data.get('command')
    print(f"[INFO] Command received: {command}")

    move_step = 10
    camera_configs = CameraConfiguration.objects.filter(name="MG1_In").values(
    "roi_x", "roi_y", "roi_width", "roi_height" )

    print(f"The value of will getting received from:{camera_configs}")

    for config in camera_configs:
        roi = {
        "x1": config["roi_x"],
        "y1": config["roi_y"],
        "x2": config["roi_width"],
        "y2": config["roi_height"],
    }
   
    if command == 'up':
        roi["y1"] -= move_step
        roi["y1"]-= move_step
    elif command == 'down':
        roi["y1"] += move_step
        roi["y1"] += move_step
    elif command == 'left':
        roi["x1"] -= move_step
        roi["x2"] -= move_step         
    elif command == 'right':
         roi["x1"]+= move_step
         roi["x2"]+= move_step
    elif command == 'quit':
        print("[INFO] Quit command received")

    return JsonResponse({'status': 'ok'})



# 20-01-2026(TUESDAY)

'''............................................START MODEL PACKAGES & LIBRARIES............................................'''                                     

import os
import cv2
import pickle
import shutil
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from django.shortcuts import render
from .models import CameraConfiguration,Attendance,Embeding_Employee
from django.conf import settings
from ultralytics import YOLO
from django.http import JsonResponse,StreamingHttpResponse
from django.views.decorators.csrf import csrf_exempt
from collections import deque
import pytz
import threading
import time
from django.utils import timezone
from datetime import timedelta

# ---------------------------------------------------------------------------------------------------
#                                     Global Model Initialization
# ---------------------------------------------------------------------------------------------------


marked_employees = set()
print(marked_employees)
latest_frame = None
_frame_buffer = deque(maxlen=1)
_processed_frame = {"frame": None}
_stop_flags = {}
IST = pytz.timezone("Asia/Kolkata")  



# ---------------------------------------------------------------------------------------------------------------------------
#                                        Global Runtime State & Constants
# ---------------------------------------------------------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------------------------------------------------------
#                                        AI Model Loading (YOLO / FaceNet / PAD)
# ---------------------------------------------------------------------------------------------------------------------------

yolo_model = YOLO(settings.YOLO_MODEL_PATH)

# ---------------------------------------------------------------------------------------------------------------------------
#                                        Load Face Recognition Model
# ---------------------------------------------------------------------------------------------------------------------------

mtcnn = MTCNN(image_size=160, margin=20, device=device)
facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
state_dict = torch.load(settings.FACE_MODEL_PATH, map_location=device)
facenet.load_state_dict(state_dict, strict=False)


# ---------------------------------------------------------------------------------------------------------------------------
#                                        Preprocessing Transform
# ---------------------------------------------------------------------------------------------------------------------------


face_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])

# ---------------------------------------------------------------------------------------------------------------------------
#                                        FACE EMBEDDING EXTRACTION
# ---------------------------------------------------------------------------------------------------------------------------

def extract_embedding(face_image):
    """Generate normalized face embedding vector."""
    with torch.no_grad():
        tensor = face_transform(face_image).unsqueeze(0).to(device).float()
        emb = facenet(tensor).cpu().numpy().flatten()
        return emb / np.linalg.norm(emb)
    
# ---------------------------------------------------------------------------------------------------------------------------
#                                        COSINE SIMILARITY CALCULATION
# ---------------------------------------------------------------------------------------------------------------------------

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ---------------------------------------------------------------------------------------------------
#                                      Registering Photos
# ---------------------------------------------------------------------------------------------------

def upload_face_embedding(request):
    if request.method == "GET":
        return render(request, "APPS/Faceuploadedpage.html")

    # ---------- FORM DATA ----------
    first_name = request.POST.get("first_name")
    last_name = request.POST.get("last_name")
    employee_no = request.POST.get("employee_no")
    gender = request.POST.get("gender")
    face_image = request.FILES.get("face_image")

    # if not all([first_name, last_name, employee_no, gender, face_image]):
    if not all([first_name, gender, face_image]):
        return JsonResponse({"error": "All fields are required"}, status=400)

    # ---------- IMAGE PROCESSING ----------
    img = Image.open(face_image).convert("RGB")
    img_np = np.array(img)

    results = yolo_model.predict(img_np, conf=0.5, imgsz=640, verbose=False)

    if not results or not results[0].boxes:
        return JsonResponse({"error": "No face detected"}, status=400)

    box = results[0].boxes.xyxy[0].cpu().numpy()
    x1, y1, x2, y2 = map(int, box)

    face_crop = img_np[y1:y2, x1:x2]
    face_pil = Image.fromarray(face_crop)

    # ---------- EMBEDDING ----------
    embedding = extract_embedding(face_pil)
    embedding_bin = pickle.dumps(embedding)

    # ---------- SAVE TO DB ----------
    Embeding_Employee.objects.create(
        first_name=first_name,
        last_name=last_name,
        employee_no=employee_no,
        gender=gender,
        face_embeding=embedding_bin
    )

    return render(request, "APPS/Faceuploadedpage.html", {
        "success": "Employee face registered successfully"
    })


# ---------------------------------------------------------------------------------------------------------------------------
#                                        LOAD DB FACE EMBEDDINGS FOR MATCHING FTP FOLDER AND OUR EMBEDING TABLE
# ---------------------------------------------------------------------------------------------------------------------------
'''

known_embeddings = []
known_employees = []

employees = Embeding_Employee.objects.exclude(face_embeding__isnull=True)

for emp in employees:
    emb = pickle.loads(emp.face_embeding)
    emb = emb / np.linalg.norm(emb)
    known_embeddings.append(emb)
    known_employees.append(emp)

print(f"[INFO] Loaded {len(known_employees)} face embeddings from DB")

# ---------- PROCESS CAMERA IMAGES ----------
for img_name in os.listdir(FOLDER_B):
    img_path = os.path.join(FOLDER_B, img_name)

    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        continue

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Detect face
    face = mtcnn(img_rgb)

    if face is None:
        print(f"[NO FACE] {img_name}")
        continue

    # Generate embedding
    with torch.no_grad():
        embedding = facenet(face.unsqueeze(0).to(device)).cpu().numpy()[0]

    embedding = embedding / np.linalg.norm(embedding)

    # Compare with DB
    best_sim = 0.0
    best_index = -1

    for idx, db_emb in enumerate(known_embeddings):
        sim = cosine_similarity(embedding, db_emb)
        if sim > best_sim:
            best_sim = sim
            best_index = idx

    # ---------- MATCH THRESHOLD ----------
    if best_sim >= 0.65:
        emp = known_employees[best_index]
        name_without_ext, ext = os.path.splitext(img_name)
        save_name = f"{emp.first_name}({name_without_ext}){ext}"
        shutil.copy(img_path, os.path.join(FOLDER_C, save_name))

        print(
            f"[MATCH] {img_name} → "
            f"{emp.first_name} {emp.last_name} ({emp.employee_no}) "
            f"[SIM={best_sim:.2f}]"
        )

    else:
        shutil.copy(
            img_path,
            os.path.join(FOLDER_UNKNOWN, f"UNKNOWN_{img_name}")
        )
        print(f"[UNKNOWN] {img_name} [SIM={best_sim:.2f}]")
'''



# 20-01-2026
# ---------------------------------------------------------------------------------------------------------------------------
#                                        EMPLOYEE FACE MATCHING & RECOGNITION
# ---------------------------------------------------------------------------------------------------------------------------

# def recognize_face(face_embedding, threshold=0.65):
#     best_match, best_sim = None, 0.0
#     for emp in Embeding_Employee.objects.filter(face_embedding__isnull=False):
#         emp_emb = emp.get_embedding()
#         sim = cosine_similarity(face_embedding, emp_emb)
#         if sim > best_sim:
#             best_match, best_sim = emp, sim

#     return (best_match, best_sim) if best_sim >= threshold else (None, best_sim)


# # ---------------------------------------------------------------------------------------------------
# #                                   INDEX PAGE – IN TIME CAMERA SELECTION VIEW
# # ---------------------------------------------------------------------------------------------------


# def index_Intime_Camera(request):
#     cameras = CameraConfiguration.objects.values_list('instance_url', flat=True)
#     print(f"[DEBUG] Cameras List: {(cameras)}")
#     return render(request, 'APPS/CameraIn.html', {'cameras': cameras})


# # ---------------------------------------------------------------------------------------------------
# #                                       STREAMING RESPONSE – IN TIME CAMERA FEED
# # ---------------------------------------------------------------------------------------------------


# def In_time_video_feed(request):
#     base_url = request.get_host()
#     print(f"[DEBUG] Project Base URL: {base_url}")
#     return StreamingHttpResponse(gen_frames(base_url),content_type='multipart/x-mixed-replace; boundary=frame')



# # ---------------------------------------------------------------------------------------------------
# #                                       FRAME GENERATOR – CAMERA PIPELINE INITIALIZER
# # ---------------------------------------------------------------------------------------------------



# @csrf_exempt
# def gen_frames(base_url):
#     try:
#         camera_config = CameraConfiguration.objects.get(instance_url=base_url)
#     except CameraConfiguration.DoesNotExist:
#         print(f"[ERROR] No camera configuration for URL: {base_url}")
#         return

#     cap_options = {}

#     # create a stop flag per camera (allows safe shutdown if needed)
#     stop_flag = {"stop": False}
#     _stop_flags[camera_config.id] = stop_flag

#     # start capture worker thread and processing worker
#     capture_t = threading.Thread(target=_capture_worker, args=(camera_config.stream_url, cap_options, stop_flag), daemon=True)
#     process_t = threading.Thread(target=_processing_worker, args=(camera_config, stop_flag), daemon=True)
#     capture_t.start()
#     process_t.start()

#     print("[INFO] Camera feed started (optimized pipeline)...")

#     try:
#         # streaming loop: send latest processed frames
#         while True:
#             frame = _processed_frame.get("frame", None)
#             if frame is None:
#                 time.sleep(0.01)
#                 continue

#             # encode and yield (640x480 JPEG)
#             _, buffer = cv2.imencode(".jpg", frame)
#             yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
#             # small sleep to avoid hogging CPU (tweak as needed)
#             time.sleep(0.01)

#     finally:
#         stop_flag["stop"] = True
#         _frame_buffer.clear()
#         _processed_frame["frame"] = None
#         print("[INFO] Camera feed closed (pipeline stopped).")


# # ---------------------------------------------------------------------------------------------------
# #                                   CAPTURE WORKER – RAW FRAME READER THREAD
# # ---------------------------------------------------------------------------------------------------


# def _capture_worker(stream_url, cap_options, stop_flag):

#     if not stream_url or stream_url.strip() in ["", "0", None]:
#         print(f"[CAPTURE WORKER] BLOCKED: Invalid stream_url → '{stream_url}'")
#         return
    
#     cap = cv2.VideoCapture(stream_url)
#     try:
#         cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
#     except Exception:
#         pass
#     for k, v in cap_options.items():
#         try:
#             cap.set(k, v)
#         except Exception:
#             pass

#     if not cap.isOpened():
#         print("[ERROR] capture_worker: Unable to open camera stream.")
#         return
    
#     while not stop_flag["stop"]:
#         ret, frame = cap.read()
#         if not ret:
#             time.sleep(0.01)
#             continue
#         _frame_buffer.append(frame)
#         time.sleep(0.001)

#     cap.release()


# # ---------------------------------------------------------------------------------------------------
# #                                   PROCESSING WORKER – PERSON DETECTION + ROI ANALYSIS
# # ---------------------------------------------------------------------------------------------------




# def _processing_worker(camera_config, stop_flag):
#     global _frame_buffer, _processed_frame
#     local_yolo = yolo_model
#     # local_face_model = face_model

#     max_faces_per_frame = 2
#     while not stop_flag["stop"]:
#         if not _frame_buffer:
#             time.sleep(0.005)
#             continue

#         frame = _frame_buffer[-1].copy()  
#         try:
#             frame_resized = cv2.resize(frame, (640, 480))
#         except Exception:
#             frame_resized = frame
#         img_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
#         try:
#             device_str = "cuda" if torch.cuda.is_available() else "cpu"
#             results = local_yolo.predict(img_rgb, conf=0.25, imgsz=640, device=device_str,half=False, verbose=False)
#             boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes else []
#         except Exception as e:
#             print("[WARN] YOLO inference failed:", e)
#             boxes = []
#         roi = {
#             "x1": camera_config.roi_x,
#             "y1": camera_config.roi_y,
#             "x2": camera_config.roi_width,
#             "y2": camera_config.roi_height,
#         }
#         try:
#             orig_w, orig_h = 1000.0, 800.0
#             scale_x = frame_resized.shape[1] / orig_w
#             scale_y = frame_resized.shape[0] / orig_h
#             rx1 = int(roi["x1"] * scale_x)
#             ry1 = int(roi["y1"] * scale_y)
#             rx2 = int(roi["x2"] * scale_x)
#             ry2 = int(roi["y2"] * scale_y)
#             cv2.rectangle(frame_resized, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
#             cv2.putText(frame_resized, "ROI", (rx1, ry1 - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
#         except Exception:
#             pass
#         face_count = 0
#         for box in boxes:
#             if face_count >= max_faces_per_frame:
#                 break
#             try:
#                 x1, y1, x2, y2 = map(int, box[:4])
#             except Exception:
#                 continue
#             cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
#             try:
#                 if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
#                     continue
#             except Exception:
#                 pass
#             face_crop = img_rgb[y1:y2, x1:x2]
#             if face_crop.size == 0:
#                 continue
#             try:
#                 face_pil = Image.fromarray(face_crop)
#                 emb = extract_embedding(face_pil)
#                 match, conf = recognize_face(emb)

#                 if match:
#                     threading.Thread(target=update_attendance, args=(match.employee_id, camera_config, match), daemon=True).start()
#                     color, label = (0, 180, 0), f"{match.name} {conf * 100:.1f}%"
#                 else:
#                     color, label = (200, 200, 200), "Unknown"
                
#                 cv2.rectangle(frame_resized, (x1, y1), (x2, y2), color, 2)
#                 cv2.putText(frame_resized, label, (x1, y1 - 10),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
#                 face_count += 1

#             except Exception as e:
#                 print(f"[WARN] Face processing error: {e}")
#                 continue

#         _processed_frame["frame"] = frame_resized
#         if torch.cuda.is_available():
#             try:
#                 torch.cuda.synchronize()
#             except Exception:
#                 pass
#         time.sleep(0.005)


# # ---------------------------------------------------------------------------------------------------
# #                               IN/OUT ATTENDANCE RECORDING ENGINE
# # ---------------------------------------------------------------------------------------------------

# def update_attendance(emp_id, camera_config, emp_obj, cooldown_minutes=0):

#     if not camera_config.stream_url or camera_config.stream_url.strip() in ["", "0", None]:
#         print(f"[ATTENDANCE] Blocked: Camera {camera_config.id} has NO valid stream URL → No attendance recorded.")
#         return
    
#     now = timezone.now().astimezone(IST)
#     att_time = now.strftime("%Y-%m-%d %H:%M:%S")
#     status = camera_config.inorout

#     last_entry = Attendance.objects.filter(employee_id=emp_id,inorout=status).order_by("-created_at").first()

#     if last_entry:
#         last_ts = last_entry.updated_at

#         if last_ts.tzinfo is None:
#             last_ts = IST.localize(last_ts)
#         else:
#             last_ts = last_ts.astimezone(IST)

#         print(f"[DEBUG] last_ts (IST): {last_ts} | now (IST): {now}")

#         if now - last_ts < timedelta(minutes=cooldown_minutes):
#             print(f"[INFO] Skipping duplicate for {emp_obj.name}")
#             return

#     # Save IST time
#     Attendance.objects.create(
#         employee_id=emp_id,
#         camera_configuration_id=camera_config.id,
#         inorout=status,
#         att_time=now.strftime("%Y-%m-%d %H:%M:%S"),
#         updated_at=att_time
#     )
#     print("the value of updated_at:",att_time)
    
#     if emp_obj.id not in marked_employees:
#         emp_name = getattr(emp_obj, 'name', f"ID-{emp_obj.employee_id}")
#         print(f"[INFO] Attendance marked for {emp_name} at {now.strftime('%I:%M:%S %p')}")
#         marked_employees.add(emp_obj.id)

#     print("Saved IST Time:", now)




