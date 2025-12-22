import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

Root_path = os.path.dirname(os.path.dirname(__file__))
csv_file_path = os.path.join(Root_path, "data",  "unn_student_data.csv")
df = pd.read_csv(csv_file_path)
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
y = df["semester_gpa"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)
model = RandomForestRegressor(n_estimators = 100, random_state = 42)
model.fit(x_train, y_train)
#testing / evaluating the model
predictions = model.predict(x_test)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("GPA Model MSE:", mse)
print("GPA Model R² Score:", r2)
Model_path = os.path.join(Root_path, "model", "semester_gpa_model.pkl")
joblib.dump(model, Model_path)
