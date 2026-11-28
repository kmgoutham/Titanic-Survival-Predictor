
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")
st.write("Predict the estimated survival probability of a Titanic passenger.")

st.divider()

pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.radio("Sex", ["Female", "Male"])

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Ticket Fare", 0.0, 500.0, 30.0)

if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        sex_value = 1 if sex == "Female" else 0

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        if probability >= 0.5:
            st.success("The model predicts survival.")
        else:
            st.warning("The model predicts non-survival.")

    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.caption(
    "Educational project using historical Titanic passenger data. "
    "Predictions are not real-world advice."
)

