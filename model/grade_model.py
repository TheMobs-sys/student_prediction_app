#importing necessary tools and libraries
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
#loading the csv file
Root_path = os.path.dirname(os.path.dirname(__file__))
csv_file_path = os.path.join(Root_path, "data", "unn_student_data.csv")
df = pd.read_csv(csv_file_path)
print(df.head())

x = df[
    [
        "attendance",
        "study_hours",
        "assignment_score",
        "test_score",
        "practical_score",
        "past_gpa",
        "course_difficulty",
        "motivation_level",
    ]
]
y = df['grade']
#quick test
print('Features shape:', x.shape)
print('Target shape:', y.shape)
print('Features columns:', x.columns)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators = 200,random_state = 42)
model.fit(x_train, y_train)
#testing the accuracy of our model
from sklearn.metrics import accuracy_score, classification_report
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test,y_pred)
print("Grade Prediction Acuuracy:", accuracy)
print(classification_report(y_test, y_pred))
#saves our model
Model_path = os.path.join(Root_path, "model", "grade_model.pkl")
joblib.dump(model, Model_path)

