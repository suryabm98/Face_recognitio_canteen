
'''Utils.py............................................START MODEL PACKAGES & LIBRARIES............................................'''                                     



import os
import numpy as np
import torch
from torchvision import transforms, models
from PIL import Image
from django.conf import settings
from django.utils.timezone import localtime, now
from .models import Attendance



# ---------------------------------------------------------------------------------------------------------------------------
#                                        Global Runtime State & Constants
# ---------------------------------------------------------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device("cuda")


# ---------------------------------------------------------------------------------------------------------------------------
#                                        Preprocessing Transform
# ---------------------------------------------------------------------------------------------------------------------------

pad_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ---------------------------------------------------------------------------------------------------------------------------
#                                        MOBILENET FACE EMBEDDING MODEL LOADER
# ---------------------------------------------------------------------------------------------------------------------------

_face_model = None

def get_face_model():
    """Loads pretrained MobileNetV2 model used for embeddings."""
    global _face_model
    if _face_model is not None:
        return _face_model

    weights = getattr(settings, "FRS_FACENET_WEIGHTS", "mobilenetv2_pad_best.pth")

    try:
        if os.path.exists(weights):
            m = models.mobilenet_v2(pretrained=False)
            m.classifier = torch.nn.Identity()  # remove last FC layer
            state = torch.load(weights, map_location=device)
            m.load_state_dict(state, strict=False)
            m.eval().to(device)
            _face_model = m
            print("[utils] MobileNetV2 model loaded successfully.")
        else:
            raise FileNotFoundError(f"Model not found at {weights}")
    except Exception as e:
        print("[utils] Error loading model:", e)
        m = models.mobilenet_v2(pretrained=True)
        m.classifier = torch.nn.Identity()
        m.eval().to(device)
        _face_model = m

    return _face_model


# ---------------------------------------------------------------------------------------------------------------------------
#                                        FACE EMBEDDING EXTRACTION (PIL IMAGE)
# ---------------------------------------------------------------------------------------------------------------------------


def extract_embedding_from_pil(face_pil: Image.Image):
    """Extracts normalized embedding vector from a PIL face image."""
    model = get_face_model()
    with torch.no_grad():
        t = pad_transform(face_pil).unsqueeze(0).to(device)
        emb = model(t).cpu().numpy().flatten()
        emb = emb / np.linalg.norm(emb)
    return emb


# ---------------------------------------------------------------------------------------------------------------------------
#                                        COSINE SIMILARITY COMPUTATION 
# ---------------------------------------------------------------------------------------------------------------------------


def cosine_similarity(a, b):
    """Computes cosine similarity between two embeddings."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------------------------------------------------------------------
#                                        EMPLOYEE DAILY IN-TIME FETCHER
# ---------------------------------------------------------------------------------------------------------------------------


def get_employee_intime(emp_id):
    """Returns today's in-time record if exists."""
    today = now().date()
    try:
        intime_record = Attendance.objects.filter(
            emp__emp_id=emp_id,
            status="In",
            timestamp__date=today
        ).earliest('timestamp')
        intime_str = localtime(intime_record.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        return intime_str
    except Attendance.DoesNotExist:
        return "No In-Time record found for today."
    

# ---------------------------------------------------------------------------------------------------------------------------
#                                        YOLO PERSON DETECTION INFERENCE RUNNER
# ---------------------------------------------------------------------------------------------------------------------------


def run_yolo_inference(image_path):
    from ultralytics import YOLO  # import inside function
    model = YOLO("/code/models/yolo_model.pt")  # path inside docker container
    results = model(image_path)
    return results

