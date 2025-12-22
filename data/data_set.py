import pandas as pd      
from sklearn.model_selection import train_test_split  
from sklearn.ensemble import RandomForestRegressor    
from sklearn.metrics import mean_squared_error, r2_score  
import joblib     
import numpy as np


n_students = 300  #creates conceived student records
#locks in the randomness. 42 is just a random number.
np.random.seed(42) 

attendance = np.random.randint(30, 101, n_students)
study_hours = np.random.randint(0, 21, n_students)
assignment_score = np.random.randint(30, 101, n_students)
test_score = np.random.randint(20, 101, n_students)
practical_score = np.random.randint(0, 101, n_students)
past_gpa = np.round(np.random.uniform(0, 5, n_students), 2)
course_difficulty = np.random.randint(1, 11, n_students)
motivation_level = np.random.randint(1, 11, n_students)

# Exam score depends on attendance, study_hours, and past_gpa (weighted)
exam_score = np.round(
    0.4*attendance + 1.5*study_hours + 5*past_gpa + np.random.normal(0, 5, n_students)
)
exam_score = np.clip(exam_score, 0, 70)  # make sure it’s within 0-70

# Course score: 30% CA + 70% Exam
ca_score = 0.3*(assignment_score + test_score + practical_score)/3
course_score = np.round(0.3*ca_score + 0.7*exam_score, 2)

# Grade based on UNN scale
grades = []
for score in course_score:
    if score >= 70: grades.append('A')
    elif score >= 60: grades.append('B')
    elif score >= 50: grades.append('C')
    elif score >= 45: grades.append('D')
    elif score >= 40: grades.append('E')
    else: grades.append('F')

# Carryover risk
carryover_risk = ['High' if g in ['E','F'] else 'Medium' if g=='D' else 'Low' for g in grades]

# Semester GPA (rough estimate)
semester_gpa = np.round([5 if g=='A' else 4 if g=='B' else 3 if g=='C' else 2 if g=='D' else 1 if g=='E' else 0 for g in grades],2)

# Combine into DataFrame
df = pd.DataFrame({
    'attendance': attendance,
    'study_hours': study_hours,
    'assignment_score': assignment_score,
    'test_score': test_score,
    'practical_score': practical_score,
    'past_gpa': past_gpa,
    'course_difficulty': course_difficulty,
    'motivation_level': motivation_level,
    'exam_score': exam_score,
    'course_score': course_score,
    'grade': grades,
    'carryover_risk': carryover_risk,
    'semester_gpa': semester_gpa
})
#CSV file created. 
df.to_csv('unn_student_data.csv', index=False)
#allows us see part of the record
print(df.head())




