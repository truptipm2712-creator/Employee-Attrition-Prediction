
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👨‍💼",
    layout="wide"
)

model = joblib.load("employee_attrition_model.pkl")
features = joblib.load("employee_attrition_features.pkl")

st.title("Employee Attrition Prediction")
st.write("Predict whether an employee is likely to leave the company.")

st.sidebar.header("Employee Details")

input_data = {}

for feature in features:
    if feature == "Age":
        input_data[feature] = st.sidebar.slider(feature, 18, 60, 30)

    elif feature == "MonthlyIncome":
        input_data[feature] = st.sidebar.number_input(
            feature, min_value=1000, max_value=20000, value=5000
        )

    else:
        input_data[feature] = 0

if st.button("Predict Attrition"):
    input_df = pd.DataFrame([input_data], columns=features)

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.error("Employee is predicted to leave.")
    else:
        st.success("Employee is predicted to stay.")
