import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

Root_path = os.path.dirname(os.path.dirname(__file__))
csv_file_path = os.path.join(Root_path, "data", "unn_student_data.csv")
df = pd.read_csv(csv_file_path)
from sklearn.preprocessing import LabelEncoder
carryover_encoder = LabelEncoder()
df["carryover_risk"] = carryover_encoder.fit_transform(df["carryover_risk"])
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
y = df["carryover_risk"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state= 42)
model = RandomForestClassifier(random_state = 42)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test,y_pred)
print("Carryover Risk Acuuracy:", accuracy)
Model_path = os.path.join(Root_path, "model", "carryover_risk_model.pkl")
joblib.dump(model, Model_path)
