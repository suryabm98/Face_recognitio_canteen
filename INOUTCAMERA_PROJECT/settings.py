from pathlib import Path
import os
from django.db import connections
from psycopg2 import OperationalError
from decouple import config



BASE_DIR = Path(__file__).resolve().parent.parent
Temp_Dir=os.path.join(BASE_DIR,'TEMP')
Static_Dir=os.path.join(BASE_DIR,'static')

SECRET_KEY = "django-insecure-dv-lojlrhcl+&q4slziyy9!f_-noa1l@+gay7nt)t@p!xb*x-b"
DEBUG = True
ALLOWED_HOSTS = ['*']


# Application definition

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "INOUTCAMERA_APP.apps.InoutcameraAppConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "INOUTCAMERA_PROJECT.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [Temp_Dir],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "INOUTCAMERA_PROJECT.wsgi.application"


# Database

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.mysql',  
        'NAME':config("DB_NAME") ,   
        'USER': config("DB_USER"),      
        'PASSWORD':config("DB_PASS") ,
        'HOST':config("DB_HOST") ,            
        'PORT':config("DB_PORT"),
    },
}
db_conn = 'default'
try:
    connection = connections[db_conn]
    connection.ensure_connection()  
    print(f"Connection to MYSQL successful!:'{connection.settings_dict['NAME']}'and User:'{connection.settings_dict['USER']}' and Host:'{connection.settings_dict['HOST']}' and Port:'{connection.settings_dict['PORT']}'")
except OperationalError as e:
    print("Connection failed:", e)

# Password validation
# https://docs.djangoproject.com/en/5.2/ref/settings/#auth-password-validators

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]


# Internationalization
LANGUAGE_CODE = "en-us"
USE_I18N = True
USE_TZ = True
TIME_ZONE = "Asia/Kolkata"


# Static files (CSS, JavaScript, Images)
STATIC_URL = "static/"
STATICFILES_DIRS=[BASE_DIR / "static",]
MEDIA_URL = '/media/'
MEDIA_ROOT = os.path.join(BASE_DIR, 'media')

# Default primary key field type
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"


DATA_UPLOAD_MAX_NUMBER_FIELDS = 100000
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folder containing your model files
MODEL_DIR = BASE_DIR  # models are next to manage.py

# Model paths
YOLO_MODEL_PATH = os.path.join(MODEL_DIR, config('YOLO_MODEL'))
FACE_MODEL_PATH = os.path.join(MODEL_DIR,config('FACE_MODEL'))
PAD_WEIGHTS_PATH = os.path.join(MODEL_DIR, config('PAD_WEIGHTS'))


# settings
# ---------------- FACE FOLDER PATHS ----------------
# FOLDER_B_PATH = config("FOLDER_B")
# FOLDER_C_PATH = config("FOLDER_C")
# FOLDER_UNKNOWN_PATH = config("FOLDER_UNKNOWN")


# Allow large folder uploads
DATA_UPLOAD_MAX_NUMBER_FILES = 10000   # or None (not recommended)
DATA_UPLOAD_MAX_MEMORY_SIZE = 524288000  # 500 MB
FILE_UPLOAD_MAX_MEMORY_SIZE = 524288000  # 500 MB
