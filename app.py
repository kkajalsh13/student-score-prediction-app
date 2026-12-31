from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().with_name("students_model.pkl")
INPUTS = {
    "hours_studied": {
        "label": "Hours studied per day",
        "min_value": 0.0,
        "max_value": 24.0,
        "value": 5.0,
        "step": 0.5,
    },
    "attendance": {
        "label": "Attendance (%)",
        "min_value": 0.0,
        "max_value": 100.0,
        "value": 90.0,
        "step": 1.0,
    },
    "previous_score": {
        "label": "Previous score",
        "min_value": 0.0,
        "max_value": 100.0,
        "value": 75.0,
        "step": 1.0,
    },
    "sleep_hours": {
        "label": "Hours of sleep per day",
        "min_value": 0.0,
        "max_value": 24.0,
        "value": 7.0,
        "step": 0.5,
    },
}


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run `python model.py` to train it."
        )

    model = joblib.load(MODEL_PATH)
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None or set(feature_names) != set(INPUTS):
        raise ValueError(
            "The saved model features do not match the inputs supported by this app."
        )
    return model


st.set_page_config(page_title="Student Score Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Final Score Predictor")
st.write(
    "Enter a student's study habits and academic information to estimate their final score."
)

try:
    model = load_model()
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()

with st.form("student_score_form"):
    st.subheader("Student information")
    values = {}
    columns = st.columns(2)
    for index, (feature, settings) in enumerate(INPUTS.items()):
        with columns[index % 2]:
            values[feature] = st.number_input(**settings)

    submitted = st.form_submit_button("Predict final score", type="primary")

if submitted:
    feature_order = model.feature_names_in_
    student_data = pd.DataFrame(
        [[values[feature] for feature in feature_order]],
        columns=feature_order,
    )
    prediction = float(model.predict(student_data)[0])

    st.subheader("Prediction")
    st.metric("Estimated final score", f"{prediction:.1f}")
    if prediction < 0 or prediction > 100:
        st.info(
            "The model returned a score outside the usual 0–100 range. "
            "This is the raw model prediction."
        )
    else:
        st.caption("Estimated score on a 0–100 scale.")