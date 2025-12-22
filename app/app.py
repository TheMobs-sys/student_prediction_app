import streamlit as st
import pandas as pd
from datetime import datetime
import numpy as np
import joblib
import os
#Loading our models to the streamlit app
Root_path = os.path.dirname(os.path.dirname(__file__))
grade_model = joblib.load(
    os.path.join(Root_path, "model", "grade_model.pkl")
)
semester_gpa_model = joblib.load(
    os.path.join(Root_path, "model", "semester_gpa_model.pkl")
)
carryover_risk_model = joblib.load(
    os.path.join(Root_path, "model", "carryover_risk_model.pkl")
)
log_file_path = os.path.join(Root_path, "logs", "prediction_history.csv")
os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

#Page title and description
st.set_page_config(
    page_title="Scholar Scope",
    layout="centered",
    page_icon="🎓"
)

st.title("🎓 Student Performance Prediction System")
st.write("Enter your academic details to predict your grade, carryover risk, and semester GPA.")
#Collecting student input
st.subheader("🧾 Student Academic Information")

with st.container():

    col1, col2 = st.columns(2)

    with col1:
        attendance = st.slider("Attendance (%)", 0, 100, 75)
        study_hours = st.number_input("Weekly Study Hours", 0, 80, 10)
        past_gpa = st.number_input("Past GPA", 0.0, 5.0, 3.0)
        motivation_level = st.slider("Motivation Level (1–10)", 1, 10, 6)

    with col2:
        assignment_score = st.number_input("Assignment Score", 0, 100, 60)
        test_score = st.number_input("Test Score", 0, 100, 55)
        practical_score = st.number_input("Practical Score", 0, 100, 50)
        course_difficulty = st.slider("Course Difficulty (1–10)", 1, 10, 5)

#Organizing inputs for models
input_data = np.array([[
    attendance,
    study_hours,
    assignment_score,
    test_score,
    practical_score,
    past_gpa,
    course_difficulty,
    motivation_level
]])
#Decoding our encoded model --(Carryover model)
carryover_map = {
      0: "Low",
      1: "Medium",
      2: "High"
            }
#Prediction block
predict_btn = st.button("🔮 Predict Performance")

if predict_btn:

# ⚠️ Input validation & warnings (ADD HERE)
    if attendance < 20:
         st.warning("⚠️ Very low attendance may affect prediction reliability.")

    if study_hours == 0:
         st.warning("⚠️ Zero study hours detected. Prediction may be inaccurate.")

    if past_gpa < 1.0:
         st.warning("⚠️ Very low past GPA detected.")

    with st.container():
         predicted_grade = grade_model.predict(input_data)[0]

#Carryover risk confidence
         risk_probs = carryover_risk_model.predict_proba(input_data)[0]
         risk_index = np.argmax(risk_probs)

         predicted_risk = carryover_map[risk_index]
         confidence = risk_probs[risk_index] * 100

         predicted_gpa = semester_gpa_model.predict(input_data)[0]
         log_data = {
             "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "Attendance": attendance,
             "Study Hours": study_hours,
             "Assignment Score": assignment_score,
             "Test Score": test_score,
             "Practical Score": practical_score,
             "Past GPA": past_gpa,
             "Course Difficulty": course_difficulty,
             "Motivation Level": motivation_level,
             "Predicted Grade": predicted_grade,
             "Carryover Risk": predicted_risk,
             "Risk Confidence (%)": round(confidence, 2),
             "Predicted Semester GPA": round(predicted_gpa, 2)
}

         log_df = pd.DataFrame([log_data])

         if os.path.exists(log_file_path):
              log_df.to_csv(log_file_path, mode="a", header=False, index=False)
         else:
              log_df.to_csv(log_file_path, index=False)

#Prediction Results Display
         st.subheader("Prediction Results")
         st.write("Predicted Grade:", predicted_grade)
         st.subheader("📘 Grade Interpretation")

         if predicted_grade in ["A", "B"]:
              st.success("Strong academic performance expected.")
         elif predicted_grade == "C":
              st.warning("Average performance. Improvement recommended.")
         else:
              st.error("At-risk academic performance. Immediate attention needed.")

         st.write(f"Carryover Risk Level: {predicted_risk} ({confidence:.1f}% confidence)")
         st.write("Expected Semester GPA:", round(predicted_gpa, 2))
#__________________________VISUAL FEEDBACK
#Semester gpa progress bar
         st.write("📊 GPA Progress")
         gpa_percentage = (predicted_gpa / 5.0) * 100
         st.progress(int(gpa_percentage))
#Carryover risk visual
         if predicted_risk == "Low":
              st.success("🟢 Carryover Risk: LOW")

         elif predicted_risk == "Medium":
              st.warning("🟡 Carryover Risk: MEDIUM")

         else:
              st.error("🔴 Carryover Risk: HIGH")
#Feature Importance
         st.subheader("What influenced the carryover risk?")
#Model's Explanation
         feature_names = [
             "Attendance",
             "Study Hours",
             "Assignment Score",
             "Test Score",
             "Practical Score",
             "Past Gpa",
             "Course Difficulty",
             "Motivation Level"
]

         importances = carryover_risk_model.feature_importances_
         feature_importance_pairs = list(zip(feature_names, importances))
         feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
         # 🔍 Top 3 Risk Contributors
         top_factors = feature_importance_pairs[:3]

         st.subheader("🔍 Key Risk Contributors")
         for feature, importance in top_factors:
          st.write(f"- {feature} ({importance * 100:.1f}%)")

# 🧠 Human-readable explanation
          st.subheader("🧠 Why this risk was predicted")
          st.write(
              "The carryover risk prediction is mainly influenced by the academic factors listed above."
)

         for feature, importance in feature_importance_pairs:
             st.write(f"{feature}: {importance * 100:.1f}%")

         importance_df = pd.DataFrame( feature_importance_pairs,
             columns = ["Feature", "Importance"]
         )
         st.bar_chart(importance_df.set_index("Feature"))
#Academic Recommendations
         st.subheader("📘 Academic Advice & Recommendations")
         if predicted_risk == "High":
             st.error(
                 "⚠️ You are at HIGH risk of carryover.\n\n"
                 "- Increase weekly study hours significantly\n"
                 "- Improve attendance consistency\n"
                 "- Seek academic counseling or tutoring\n"
                 "- Focus on assignments and tests early"
    )

         elif predicted_risk == "Medium":
              st.warning(
                "⚠️ You are at MODERATE risk of carryover.\n\n"
                "- Maintain steady attendance\n"
                "- Improve time management\n"
                "- Strengthen weak course areas\n"
                "- Avoid last-minute studying"
    )

         else:
              st.success(
                "✅ You are at LOW risk of carryover.\n\n"
                "- Maintain your current study habits\n"
                "- Stay consistent with attendance\n"
                "- Prepare early for exams"
    )

         if predicted_gpa < 2.0:
              st.error(
                 "📉 Expected GPA is critically low.\n\n"
                 "Immediate academic intervention is recommended."
    )

         elif predicted_gpa < 3.0:
             st.warning(
                "📊 Expected GPA is below average.\n\n"
                "You should improve consistency and exam preparation."
    )

         else:
             st.success(
                "📈 Expected GPA is strong.\n\n"
                "Keep up the good academic performance."
    )

st.caption(
    "⚠️ This prediction is advisory only and should not replace official academic decisions."
)
st.divider()
st.subheader("📂 Prediction History")

if os.path.exists(log_file_path):
    history_df = pd.read_csv(log_file_path)
    st.dataframe(history_df)
else:
    st.info("No prediction history yet.")
