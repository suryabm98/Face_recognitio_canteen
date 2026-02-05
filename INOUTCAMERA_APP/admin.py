from django.contrib import admin
from .models import EmployeeFace, VwEmployeeInfo, CameraLocation, CameraConfiguration, Attendance


# -------------------- EmployeeFace --------------------
@admin.register(EmployeeFace)
class EmployeeFaceAdmin(admin.ModelAdmin):
    list_display = ("id", "employee_id", "status", "register_on", "created_at", "updated_at")
    search_fields = ("employee_id",)
    list_filter = ("status",)
    readonly_fields = ("created_at", "updated_at", "register_on")


# -------------------- VwEmployeeInfo --------------------
@admin.register(VwEmployeeInfo)
class VwEmployeeInfoAdmin(admin.ModelAdmin):
    list_display = ("id", "employee_no", "name", "designation_name", "department_name")
    search_fields = ("employee_no", "name", "department_name")
    list_filter = ("department_name", "designation_name")


# -------------------- CameraLocation --------------------
@admin.register(CameraLocation)
class CameraLocationAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "status", "display_order", "created_at", "updated_at")
    search_fields = ("name",)
    list_filter = ("status",)
    readonly_fields = ("created_at", "updated_at")


# -------------------- CameraConfiguration --------------------
@admin.register(CameraConfiguration)
class CameraConfigurationAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "camera_location_id", "instance_url", "stream_url", "inorout", "status")
    search_fields = ("name", "instance_url", "stream_url")
    list_filter = ("status", "inorout")
    readonly_fields = ("created_at", "updated_at")


# -------------------- Attendance --------------------
@admin.register(Attendance)
class AttendanceAdmin(admin.ModelAdmin):
    list_display = ("id", "status", "created_by", "created_at", "updated_by","updated_at","display_order","employee_id","camera_configuration_id","inorout","att_time")
    search_fields = ("employee_id",)
    list_filter = ("inorout", "status")
    readonly_fields = ("created_at", "updated_at")

