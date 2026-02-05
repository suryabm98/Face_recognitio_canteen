from django import forms

class EmployeeRegistrationForm(forms.Form):
    employee_number = forms.CharField(max_length=64)
    name = forms.CharField(max_length=200)
    department = forms.CharField(max_length=100, required=False)
    face_image = forms.ImageField()