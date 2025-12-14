import os
import traceback
import joblib
import streamlit as st
import numpy as np
import pickle



# -------------------------------
# Load saved objects
# -------------------------------

def _safe_load(path, name, required=True):
    if not os.path.exists(path):
        if required:
            st.error(f"Required file not found: {path}")
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"Failed loading {name} from {path}: {e}")
        return None

poly = _safe_load("poly.pkl", "poly transformer", required=True)

# model loader: try pickle, then joblib, then fallback sav files
def _load_model_with_fallback():
    candidates = ["poly_model.pkl", "finalized_model.sav", "DTfinalized_model.sav"]
    last_err = None
    for path in candidates:
        if not os.path.exists(path):
            continue
        # try pickle first
        try:
            with open(path, "rb") as f:
                m = pickle.load(f)
            st.info(f"Loaded model from {path} using pickle")
            return m
        except Exception as e_pick:
            last_err = e_pick
        # try joblib
        try:
            m = joblib.load(path)
            st.info(f"Loaded model from {path} using joblib")
            return m
        except Exception as e_job:
            last_err = e_job
    if last_err is not None:
        st.error(f"Failed loading model. Last error: {last_err}")
    return None

model = _load_model_with_fallback()
scaler = _safe_load("scaler.pkl", "scaler", required=False)

if poly is None or model is None:
    st.stop()


# -------------------------------
# Streamlit UI
# -------------------------------

st.title(" Health Insurance Cost Prediction")
st.write("Enter customer details to estimate the insurance cost")

age = st.number_input("Age", min_value=0, max_value=100, value=30)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
#bloodpressure = st.number_input("Blood Pressure", min_value=50, max_value=200, value=120)
children = st.number_input("Number of Children", min_value=0, max_value=5, value=0)

gender = st.selectbox("Gender", ["Female", "Male"])
#diabetic = st.selectbox("Diabetic", ["No", "Yes"])
smoker = st.selectbox("Smoker", ["No", "Yes"])
region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])


# -------------------------------
# Manual Encoding
# -------------------------------

gender_male = 1 if gender == "Male" else 0
#diabetic_yes = 1 if diabetic == "Yes" else 0
smoker_yes = 1 if smoker == "Yes" else 0

region_northwest = 1 if region == "northwest" else 0
region_southeast = 1 if region == "southeast" else 0
region_southwest = 1 if region == "southwest" else 0
# northeast is the reference category


# -------------------------------
# Prepare input data
# -------------------------------

input_data = np.asarray([
    [
        age,
        bmi,
        # bloodpressure,
        children,
        gender_male,
        # diabetic_yes,
        smoker_yes,
        region_northwest,
        region_southeast,
        region_southwest,
    ]
], dtype=float)

# Apply polynomial features (guarded)
try:
    input_data = poly.transform(input_data)
except Exception as e:
    st.error("Feature transformation failed. The transformer may expect a different number of input features.")
    st.error(str(e))
    st.text(traceback.format_exc())
    input_data = None

# Apply scaling if scaler exists
if input_data is not None and scaler is not None:
    try:
        input_data = scaler.transform(input_data)
    except Exception as e:
        st.error("Scaler transform failed.")
        st.error(str(e))
        st.text(traceback.format_exc())
        input_data = None


# -------------------------------
# Prediction
# -------------------------------

if st.button("Predict Insurance Cost"):
    if input_data is None:
        st.error("Cannot make a prediction because input preprocessing failed.")
    else:
        try:
            prediction = model.predict(input_data)
            st.success(f"Estimated Insurance Cost: ₹ {prediction[0]:,.2f}")
        except Exception as e:
            st.error("Model prediction failed.")
            st.error(str(e))
            st.text(traceback.format_exc())