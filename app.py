
# ==========================================================
# HEART DISEASE PREDICTION SYSTEM
# Professional Machine Learning Web Application
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# 2. PROFESSIONAL CSS DESIGN
# ==========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #17365D;
}

.subtitle {
    color: #64748B;
    font-size: 16px;
}

.section-title {
    color: #17365D;
    font-size: 23px;
    font-weight: 700;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

.stButton > button {
    background-color: #176B87;
    color: white;
    border-radius: 9px;
    height: 48px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #12566D;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# 3. LOAD MACHINE LEARNING MODEL
# ==========================================================

@st.cache_resource
def load_artifacts():

    model_path = Path("heart_disease_model.pkl")
    scaler_path = Path("scaler.pkl")

    if not model_path.exists():
        raise FileNotFoundError(
            "heart_disease_model.pkl not found."
        )

    if not scaler_path.exists():
        raise FileNotFoundError(
            "scaler.pkl not found."
        )

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    with open(scaler_path, "rb") as file:
        scaler = pickle.load(file)

    return model, scaler


try:
    model, scaler = load_artifacts()
    model_loaded = True

except Exception as error:
    model_loaded = False
    st.error(f"Model loading error: {error}")
    st.stop()

# ==========================================================
# 4. SIDEBAR
# ==========================================================

st.sidebar.title("❤️ HeartCare AI")

st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Heart Disease Prediction",
        "Prediction History",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("Machine Learning Model Loaded")

st.sidebar.caption(
    "Healthcare Prediction Application"
)

st.sidebar.caption(
    "Developed using Python and Streamlit"
)

# ==========================================================
# 5. HEADER
# ==========================================================

st.markdown(
    '<div class="main-title">'
    '❤️ Heart Disease Prediction System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Healthcare Analytics Using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================================
# 6. FEATURE INFORMATION
# ==========================================================

feature_names = [
    'age',
    'sex',
    'cp',
    'trestbps',
    'chol',
    'fbs',
    'restecg',
    'thalach',
    'exang',
    'oldpeak',
    'slope',
    'ca',
    'thal'
]

# ==========================================================
# 7. SESSION STATE
# ==========================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ==========================================================
# 8. DASHBOARD
# ==========================================================

if menu == "Dashboard":

    st.subheader("📊 Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Machine Learning",
        "Active"
    )

    col2.metric(
        "Input Features",
        "13"
    )

    col3.metric(
        "Model Status",
        "Ready"
    )

    st.divider()

    st.subheader("About the Application")

    st.write("""
    This application uses a trained Machine Learning model
    to predict the likelihood of a positive or negative
    heart disease classification based on 13 health parameters.

    Users can enter patient information and obtain a model
    prediction with an estimated class probability when
    supported by the trained model.
    """)

    st.info(
        "Navigate to Heart Disease Prediction to enter "
        "health parameters and generate a prediction."
    )

    st.subheader("Technology Stack")

    t1, t2, t3, t4 = st.columns(4)

    t1.markdown("🐍 **Python**")
    t2.markdown("📊 **Pandas**")
    t3.markdown("🤖 **Scikit-learn**")
    t4.markdown("🌐 **Streamlit**")

# ==========================================================
# 9. HEART DISEASE PREDICTION
# ==========================================================

elif menu == "Heart Disease Prediction":

    st.subheader("👨‍⚕️ Patient Health Assessment")

    st.write(
        "Enter the following health parameters."
    )

    with st.form("heart_prediction_form"):

        st.markdown("### 1. Personal Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input(
                "Age (years)",
                min_value=1,
                max_value=120,
                value=45
            )

        with c2:
            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x:
                "Female" if x == 0 else "Male"
            )

        with c3:
            cp = st.selectbox(
                "Chest Pain Type",
                [0, 1, 2, 3]
            )

        st.divider()

        st.markdown("### 2. Clinical Parameters")

        c1, c2, c3 = st.columns(3)

        with c1:
            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                50, 250, 120
            )

            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                50, 600, 200
            )

        with c2:
            fbs = st.selectbox(
                "Fasting Blood Sugar",
                [0, 1],
                format_func=lambda x:
                "Greater than 120 mg/dl" if x == 1
                else "Less than or equal to 120 mg/dl"
            )

            restecg = st.selectbox(
                "Resting ECG Results",
                [0, 1, 2]
            )

        with c3:
            thalach = st.number_input(
                "Maximum Heart Rate",
                50, 250, 150
            )

            exang = st.selectbox(
                "Exercise Induced Angina",
                [0, 1],
                format_func=lambda x:
                "Yes" if x == 1 else "No"
            )

        st.divider()

        st.markdown("### 3. Additional Parameters")

        c1, c2, c3 = st.columns(3)

        with c1:
            oldpeak = st.number_input(
                "Oldpeak",
                0.0, 10.0, 1.0,
                step=0.1
            )

        with c2:
            slope = st.selectbox(
                "Slope",
                [0, 1, 2]
            )

        with c3:
            ca = st.selectbox(
                "Number of Major Vessels",
                [0, 1, 2, 3, 4]
            )

        thal = st.selectbox(
            "Thalassemia",
            [0, 1, 2, 3]
        )

        st.divider()

        submit = st.form_submit_button(
            "🔍 Generate Heart Disease Prediction",
            use_container_width=True
        )

    # ======================================================
    # 10. PREDICTION PROCESSING
    # ======================================================

    if submit:

        input_data = pd.DataFrame(
            [[
                age, sex, cp, trestbps, chol,
                fbs, restecg, thalach, exang,
                oldpeak, slope, ca, thal
            ]],
            columns=feature_names
        )

        try:

            scaled_data = scaler.transform(input_data)

            prediction = int(
                model.predict(scaled_data)[0]
            )

            probability = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    scaled_data
                )[0]

                classes = list(model.classes_)

                if 1 in classes:
                    positive_index = classes.index(1)
                    probability = float(
                        probabilities[positive_index]
                    )

            st.divider()

            st.subheader("📋 Prediction Results")

            if prediction == 1:

                st.error(
                    "⚠️ Positive Heart Disease Prediction"
                )

                st.write(
                    "The model classified this input "
                    "as class 1."
                )

            else:

                st.success(
                    "✅ Negative Heart Disease Prediction"
                )

                st.write(
                    "The model classified this input "
                    "as class 0."
                )

            # Probability visualization

            if probability is not None:

                st.markdown(
                    "### Prediction Probability"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Positive Class Probability",
                    f"{probability * 100:.2f}%"
                )

                col2.metric(
                    "Negative Class Probability",
                    f"{(1-probability) * 100:.2f}%"
                )

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        title={
                            "text": "Positive Class Probability"
                        },
                        gauge={
                            "axis": {
                                "range": [0, 100]
                            },
                            "bar": {
                                "color": "#176B87"
                            },
                            "steps": [
                                {
                                    "range": [0, 50],
                                    "color": "#D9EAD3"
                                },
                                {
                                    "range": [50, 100],
                                    "color": "#FCE4D6"
                                }
                            ]
                        }
                    )
                )

                fig.update_layout(
                    height=300,
                    margin=dict(
                        l=20, r=20, t=60, b=20
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # Patient summary

            st.subheader("Patient Input Summary")

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

            # Save history

            result_text = (
                "Positive" if prediction == 1
                else "Negative"
            )

            history_record = {
                "Date & Time": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "Age": age,
                "Sex": "Male" if sex == 1 else "Female",
                "Prediction": result_text,
                "Positive Probability": (
                    f"{probability * 100:.2f}%"
                    if probability is not None
                    else "Not available"
                )
            }

            st.session_state.prediction_history.append(
                history_record
            )

            # Download report

            report = pd.DataFrame([history_record])

            csv = report.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="📥 Download Prediction Report",
                data=csv,
                file_name="heart_prediction_report.csv",
                mime="text/csv"
            )

            st.caption(
                "Educational demonstration only. "
                "This prediction is not a medical diagnosis."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

# ==========================================================
# 11. PREDICTION HISTORY
# ==========================================================

elif menu == "Prediction History":

    st.subheader("📁 Prediction History")

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        history_csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download History",
            data=history_csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.rerun()

    else:

        st.info(
            "No prediction records available yet."
        )

# ==========================================================
# 12. ABOUT PROJECT
# ==========================================================

elif menu == "About Project":

    st.subheader("ℹ️ About This Project")

    st.write("""
    **Project Title:** Heart Disease Prediction Using
    Machine Learning

    **Project Type:** Healthcare Data Science Project

    **Programming Language:** Python

    **Frontend:** Streamlit

    **Data Processing:** Pandas and NumPy

    **Machine Learning:** Scikit-learn

    **Visualization:** Plotly

    **Model Input:** 13 clinical and demographic features

    **Prediction Output:** Class 0 or Class 1
    """)

    st.subheader("Machine Learning Features")

    st.write("""
    1. Age
    2. Sex
    3. Chest Pain Type
    4. Resting Blood Pressure
    5. Cholesterol
    6. Fasting Blood Sugar
    7. Resting ECG
    8. Maximum Heart Rate
    9. Exercise Induced Angina
    10. Oldpeak
    11. Slope
    12. Number of Major Vessels
    13. Thalassemia
    """)

    st.warning("""
    Medical Disclaimer:

    This application is developed for educational and
    demonstration purposes. Machine Learning predictions
    should not be used to diagnose, treat, or rule out
    heart disease. Always consult a qualified healthcare
    professional.
    """)

# ==========================================================
# 13. FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#64748B;">
        <b>Heart Disease Prediction System</b><br>
        Machine Learning | Python | Streamlit<br>
        Educational Data Science Project
    </div>
    """,
    unsafe_allow_html=True
)
