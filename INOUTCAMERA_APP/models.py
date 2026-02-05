import pickle
from django.db import models
# from django.utils import timezone
# import uuid

# -------------------- Employee Face ------------------
class EmployeeFace(models.Model):
    id = models.AutoField(primary_key=True)
    status = models.BooleanField(default=True, null=True, blank=True)
    created_by = models.UUIDField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_by = models.UUIDField(null=True, blank=True)
    updated_at = models.DateTimeField(null=True, blank=True)
    display_order = models.IntegerField(null=True, blank=True)
    face_embedding = models.BinaryField(null=True, blank=True)
    register_on = models.DateTimeField(auto_now_add=True)
    employee_id = models.IntegerField(null=True, blank=True)

    def set_embedding(self, emb):
        self.embedding = pickle.dumps(emb)

    def get_embedding(self):
        return pickle.loads(self.face_embedding)

    def get_id(self):
        return f"{self.id}"

    def __str__(self):
        return f"{self.register_on}"

    class Meta:
        managed = False
        db_table = 'employee_face'


# -------------------- VW Employee Info ------------------
class VwEmployeeInfo(models.Model):
    id = models.AutoField(primary_key=True)
    employee_id = models.IntegerField(null=True, blank=True)
    employee_no = models.CharField(max_length=255, null=True, blank=True)
    name = models.CharField(max_length=255, null=True, blank=True)
    designation_name = models.CharField(max_length=255, null=True, blank=True)
    department_name = models.CharField(max_length=255, null=True, blank=True)
    employee_photo = models.TextField(null=True, blank=True)
    face_embedding = models.BinaryField(null=True, blank=True)

    class Meta:
        managed = False
        db_table = "vw_employee_info"
    
    def get_embedding(self):
        return pickle.loads(self.face_embedding)

    def __str__(self):
        return f"{self.employee_no} - {self.name} ({self.department_name})"


# -------------------- Camera Location ------------------
class CameraLocation(models.Model):
    id = models.AutoField(primary_key=True)
    status = models.BooleanField(default=True, null=True, blank=True)
    created_by_id = models.UUIDField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True, null=True, blank=True)
    display_order = models.IntegerField(null=True, blank=True)
    name = models.CharField(max_length=255)

    class Meta:
        managed = False
        db_table = 'camera_location'

    def __str__(self):
        return self.name


# -------------------- Camera Configuration ------------------
class CameraConfiguration(models.Model):
    id = models.AutoField(primary_key=True)
    status = models.BooleanField(default=True, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    display_order = models.IntegerField(null=True, blank=True)
    camera_location_id = models.IntegerField(null=True, blank=True)
    name = models.CharField(max_length=255, null=True, blank=True)
    instance_url = models.CharField(max_length=255, null=True, blank=True)
    stream_url = models.CharField(max_length=255, null=True, blank=True)
    inorout = models.CharField(max_length=100, null=True, blank=True)
    roi_x = models.IntegerField(null=True, blank=True)
    roi_y = models.IntegerField(null=True, blank=True)
    roi_height = models.IntegerField(null=True, blank=True)
    roi_width = models.IntegerField(null=True, blank=True)

    class Meta:
        managed = False
        db_table = 'camera_configuration'

    def __str__(self):
        return f"{self.name} ({self.camera_location_id})"


# -------------------- Attendance ------------------



class Attendance(models.Model):
    id = models.BigAutoField(primary_key=True)
    status = models.BooleanField(default=True)
    created_by = models.BigIntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_by = models.BigIntegerField(null=True, blank=True)
    updated_at=models.CharField(max_length=100, null=True, blank=True)
    display_order = models.IntegerField(null=True, blank=True)
    employee_id = models.BigIntegerField(null=True, blank=True)
    camera_configuration_id = models.BigIntegerField(null=True, blank=True)
    inorout = models.CharField(max_length=100, null=True, blank=True)
    att_time = models.CharField(max_length=100, null=True, blank=True)
    

    class Meta:
        db_table = 'attendance'
        managed = False 

    def __str__(self):
        return f"Attendance ID: {self.id} | Employee ID: {self.employee_id} | In/Out: {self.inorout or 'N/A'}"


class Embeding_Employee(models.Model):
    first_name = models.CharField(max_length=100)
    last_name = models.CharField(max_length=100)
    employee_no = models.CharField(max_length=50)
    gender = models.CharField(max_length=10)
    image = models.ImageField(upload_to="employee_images/", null=True, blank=True)
    face_embeding=models.BinaryField(null=True, blank=True)

    class Meta:
        db_table = 'embeding_employee'
        managed = False 

    def get_embedding(self):
        return pickle.loads(self.face_embeding)

    def __str__(self):
        return f"{self.face_embeding}"
    
class Employees_embeding(models.Model):
    id = models.AutoField(primary_key=True)
    employee_name = models.CharField(max_length=100, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "captured_employee"
        managed = False
