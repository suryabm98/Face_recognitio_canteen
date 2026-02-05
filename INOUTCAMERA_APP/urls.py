# from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static 
from . import views 

urlpatterns = [
    
    # path('', views.upload_face_embedding, name='home'),   
    # path('upload_face/', views.upload_face_embedding, name='upload_face_embedding'),

    path('', views.index_Intime_Camera, name='home'),
    path('Intime_Camera/', views.index_Intime_Camera, name='index_Intime_Camera'),  
    path('In_time_video_feed/', views.In_time_video_feed, name='In_time_video_feed'),
    path('handle_action/', views.handle_action, name='handle_action'),
]+ static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
