import streamlit as st
import pandas as pd
import joblib

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MediSense | Disease Risk Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM UI / THEME
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 12% 4%, rgba(220,38,38,.08), transparent 28%),
                    radial-gradient(circle at 88% 8%, rgba(239,68,68,.05), transparent 25%), #15171d;
        color: #e5e7eb;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1380px; padding-top: 2rem; padding-bottom: 3rem; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #24191b 0%, #171719 100%);
        border-right: 1px solid rgba(248,113,113,.18);
    }
    section[data-testid="stSidebar"] .block-container { padding: 1.5rem 1.15rem; }
    .brand { display:flex; align-items:center; gap:12px; margin-bottom:8px; }
    .brand-icon {
        width:44px; height:44px; border-radius:13px; display:flex; align-items:center; justify-content:center;
        font-size:25px; font-weight:900; color:white; background:linear-gradient(135deg,#b91c1c,#ef4444);
        box-shadow:0 10px 28px rgba(220,38,38,.28);
    }
    .brand-name { font-size:23px; font-weight:800; letter-spacing:-.5px; color:#fff7f7; }
    .brand-subtitle { color:#b8a8aa; font-size:12px; margin:2px 0 22px 56px; }
    .sidebar-label { color:#eadfe0; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px; }
    section[data-testid="stSidebar"] [role="radiogroup"] label { border-radius:10px; padding:5px 8px; }
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(239,68,68,.08); }

    .topbar { display:flex; justify-content:space-between; align-items:center; margin-bottom:22px; }
    .eyebrow { color:#f87171; font-size:12px; font-weight:800; text-transform:uppercase; letter-spacing:1.5px; margin-bottom:5px; }
    .page-title { font-size:34px; line-height:1.15; font-weight:800; letter-spacing:-1px; color:#fff7f7; margin:0; }
    .page-subtitle { color:#b9b0b1; font-size:15px; margin-top:7px; }
    .status-pill { display:inline-flex; align-items:center; gap:7px; padding:8px 13px; border-radius:999px; background:rgba(34,197,94,.09); border:1px solid rgba(34,197,94,.20); color:#9ae6b4; font-size:12px; font-weight:700; }
    .status-dot { width:7px; height:7px; border-radius:50%; background:#22c55e; box-shadow:0 0 10px #22c55e; }

    .hero-card {
        padding:34px; border-radius:24px; border:1px solid rgba(248,113,113,.25);
        background:linear-gradient(135deg,rgba(255,255,255,.98),rgba(255,247,247,.97));
        box-shadow:0 20px 55px rgba(0,0,0,.20); margin-bottom:22px;
    }
    .hero-title { font-size:42px; font-weight:850; line-height:1.05; letter-spacing:-1.5px; color:#1f2937; margin-bottom:12px; }
    .hero-title span { color:#dc2626; }
    .hero-text { max-width:780px; color:#5b616b; font-size:16px; line-height:1.7; }
    .hero-badges { display:flex; flex-wrap:wrap; gap:9px; margin-top:20px; }
    .badge { padding:7px 11px; border-radius:999px; background:#fff1f2; border:1px solid #fecdd3; color:#991b1b; font-size:12px; font-weight:700; }
    .section-title { font-size:22px; font-weight:800; color:#f8fafc; margin:26px 0 13px 0; }

    .disease-card { min-height:205px; padding:23px; border-radius:19px; border:1px solid #e5e7eb; background:#fff; box-shadow:0 12px 32px rgba(0,0,0,.14); transition:transform .2s ease,border-color .2s ease; }
    .disease-card:hover { transform:translateY(-3px); border-color:#fca5a5; }
    .card-icon { font-size:29px; margin-bottom:10px; color:#dc2626; font-weight:900; }
    .card-title { color:#1f2937; font-size:18px; font-weight:800; margin-bottom:8px; }
    .card-text { color:#667085; font-size:13px; line-height:1.6; }
    .step-card { padding:19px; min-height:135px; border-radius:17px; background:#fff; border:1px solid #e5e7eb; box-shadow:0 10px 28px rgba(0,0,0,.12); }
    .step-number { display:inline-flex; width:31px; height:31px; align-items:center; justify-content:center; border-radius:10px; background:#dc2626; color:#fff; font-weight:800; font-size:13px; margin-bottom:10px; }
    .step-title { color:#1f2937; font-weight:750; margin-bottom:5px; }
    .step-text { color:#667085; font-size:12px; line-height:1.5; }

    .assessment-card { padding:26px; border-radius:21px; border:1px solid #e5e7eb; background:#fff; box-shadow:0 15px 45px rgba(0,0,0,.16); }
    .form-heading { color:#1f2937; font-size:18px; font-weight:800; margin-bottom:5px; }
    .form-description { color:#667085; font-size:13px; margin-bottom:18px; }
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div { background-color:#f8fafc; border-color:#d1d5db; border-radius:10px; }
    div[data-baseweb="input"] input, div[data-baseweb="select"] span { color:#1f2937; }
    label[data-testid="stWidgetLabel"] p { color:#374151; font-size:13px; font-weight:650; }
    .stButton > button, button[kind="primary"], button[data-testid="stFormSubmitButton"] { border-radius:11px !important; border:0 !important; min-height:45px; font-weight:750 !important; background:linear-gradient(135deg,#b91c1c,#ef4444) !important; color:white !important; box-shadow:0 8px 24px rgba(220,38,38,.24); }
    .stButton > button:hover, button[data-testid="stFormSubmitButton"]:hover { filter:brightness(1.07); transform:translateY(-1px); }

    .result-card { padding:27px; border-radius:21px; margin-top:22px; border:1px solid #e5e7eb; background:#fff; box-shadow:0 15px 40px rgba(0,0,0,.14); }
    .result-card.low { border-color:rgba(34,197,94,.28); background:linear-gradient(135deg,#f0fdf4,#fff); }
    .result-card.high { border-color:rgba(220,38,38,.30); background:linear-gradient(135deg,#fff1f2,#fff); }
    .result-label { color:#667085; font-size:12px; text-transform:uppercase; letter-spacing:1.2px; font-weight:800; }
    .result-status { font-size:27px; font-weight:850; margin:5px 0 12px 0; }
    .result-status.low-text { color:#15803d; }
    .result-status.high-text { color:#b91c1c; }
    .risk-number { font-size:40px; font-weight:850; color:#1f2937; line-height:1; }
    .risk-caption { color:#667085; font-size:12px; margin-top:7px; }
    .result-note { margin-top:17px; padding:12px 14px; border-radius:11px; background:#f8fafc; color:#59636f; font-size:12px; line-height:1.55; }

    div[data-testid="stMetric"] { background:#fff; border:1px solid #e5e7eb; padding:17px; border-radius:16px; box-shadow:0 10px 28px rgba(0,0,0,.12); }
    div[data-testid="stMetricLabel"] { color:#667085; }
    div[data-testid="stMetricValue"] { color:#1f2937; }
    .about-card { padding:23px; border-radius:18px; border:1px solid #e5e7eb; background:#fff; min-height:175px; box-shadow:0 10px 28px rgba(0,0,0,.12); }
    .tech-card { padding:17px 18px; border-radius:16px; border:1px solid #e5e7eb; background:#fff; min-height:92px; box-shadow:0 8px 24px rgba(0,0,0,.10); }
    .tech-name { color:#1f2937; font-size:16px; font-weight:800; margin-bottom:7px; }
    .tech-purpose { color:#667085; font-size:12px; line-height:1.45; }
    .footer { text-align:center; color:#9ca3af; font-size:11px; padding:28px 0 4px 0; }
    .disclaimer { margin-top:22px; padding:16px 18px; border-radius:14px; border:1px solid rgba(220,38,38,.18); background:rgba(220,38,38,.07); color:#e5e7eb; font-size:12px; line-height:1.6; }
    .medical-plus { color:#dc2626; font-weight:900; }
    div[role="radiogroup"] { gap:3px; }
    @media (max-width:900px) { .hero-title{font-size:31px;} .page-title{font-size:27px;} }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# LOAD MODELS / DATA
# ============================================================

diabetes_model = joblib.load("models/diabetes_model.pkl")

heart_model = joblib.load("models/heart_model.pkl")
heart_preprocessor = joblib.load("models/heart_preprocessor.pkl")
heart_scaler = joblib.load("models/heart_scaler.pkl")

liver_model = joblib.load("models/liver_model.pkl")
liver_preprocessor = joblib.load("models/liver_preprocessor.pkl")
liver_scaler = joblib.load("models/liver_scaler.pkl")

df = pd.read_csv("data/diabetes.csv")

zero_as_missing = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

median_values = df[zero_as_missing].replace(0, pd.NA).median()

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">✚</div>
            <div class="brand-name">MediSense</div>
        </div>
        <div class="brand-subtitle">ML Based health risk assessment</div>
        <div class="sidebar-label">Navigation</div>
        """,
        unsafe_allow_html=True,
    )

    selected_disease = st.radio(
        "Navigation",
        [
            "Home",
            "Diabetes",
            "Heart Disease",
            "Liver Disease",
            "Model Performance",
            "About",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown(
        """
        <div style="
            padding:15px;
            border-radius:15px;
            background:linear-gradient(135deg,rgba(99,102,241,.12),rgba(6,182,212,.08));
            border:1px solid rgba(99,102,241,.18);
        ">
            <div style="font-weight:800;color:#e2e8f0;margin-bottom:6px;">
                🔒 Privacy-first demo
            </div>
            <div style="font-size:11px;line-height:1.55;color:#94a3b8;">
                Entered values are used for the current model assessment.
                This academic application is intended for demonstration purposes.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="footer">MediSense • Academic ML Project<br>2026–2027</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def render_topbar(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="topbar">
            <div>
                <div class="eyebrow">{eyebrow}</div>
                <div class="page-title">{title}</div>
                <div class="page-subtitle">{subtitle}</div>
            </div>
            <div class="status-pill">
                <span class="status-dot"></span>
                Models Ready
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(prediction, risk_percentage, disease_name):
    is_high = prediction == 1
    card_class = "high" if is_high else "low"
    text_class = "high-text" if is_high else "low-text"

    if is_high:
        status = "⚠️ Higher Risk Category"
        message = (
            "The model has placed this input in the higher-risk category. "
            "This is a model-generated screening result, not a diagnosis."
        )
    else:
        status = "✓ Lower Risk Category"
        message = (
            "The model has placed this input in the lower-risk category. "
            "A lower model score does not guarantee the absence of disease."
        )

    st.markdown(
        f"""
        <div class="result-card {card_class}">
            <div class="result-label">{disease_name} • Assessment Result</div>
            <div class="result-status {text_class}">{status}</div>
            <div class="risk-number">{risk_percentage:.2f}%</div>
            <div class="risk-caption">Model-estimated risk score</div>
            <div class="result-note">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(
        min(max(float(risk_percentage) / 100, 0.0), 1.0),
        text=f"Estimated score: {risk_percentage:.2f}%",
    )


def render_disclaimer():
    st.markdown(
        """
        <div class="disclaimer">
            <strong>⚠️ Important:</strong> MediSense provides preliminary
            machine-learning based risk assessment for educational/project
            purposes. Results are not a medical diagnosis and should not
            replace consultation with a qualified healthcare professional.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# HOME
# ============================================================

if selected_disease == "Home":

    st.markdown(
        """
        <div class="hero-card">
            <div class="eyebrow">Machine Learning • Health Technology</div>
            <div class="hero-title">
                Welcome to <span>MediSense</span>
            </div>
            <div class="hero-text">
                A modern machine-learning based application for preliminary
                disease risk assessment across Diabetes, Heart Disease and
                Liver Disease. Enter relevant health parameters and receive
                a model-estimated risk category in seconds.
            </div>
            <div class="hero-badges">
                <span class="badge">🩸 Diabetes</span>
                <span class="badge">❤️ Heart Disease</span>
                <span class="badge">🧪 Liver Disease</span>
                <span class="badge">🤖 Machine Learning</span>
                <span class="badge">📊 Model Evaluation</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Choose an Assessment</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    cards = [
        (
            col1,
            "✚",
            "Diabetes",
            "Assess diabetes-related risk using glucose, blood pressure, BMI, age and other health measurements.",
        ),
        (
            col2,
            "✚",
            "Heart Disease",
            "Assess heart-disease-related risk using age, chest pain type, cholesterol, blood pressure and heart rate.",
        ),
        (
            col3,
            "✚",
            "Liver Disease",
            "Assess liver-disease-related risk using bilirubin, liver enzymes, proteins, albumin and related parameters.",
        ),
    ]

    for col, icon, title, text in cards:
        with col:
            st.markdown(
                f"""
                <div class="disease-card">
                    <div class="card-icon">{icon}</div>
                    <div class="card-title">{title}</div>
                    <div class="card-text">{text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-title">How MediSense Works</div>', unsafe_allow_html=True)

    steps = [
        ("1", "Enter Health Information", "Provide the required parameters for the selected assessment."),
        ("2", "Process the Data", "The input follows the same preprocessing approach used during model training."),
        ("3", "Run the ML Model", "The trained disease-specific model analyzes the supplied values."),
        ("4", "View Risk Assessment", "The application displays a model-estimated category and percentage."),
    ]

    cols = st.columns(4)
    for col, (num, title, text) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-number">{num}</div>
                    <div class="step-title">{title}</div>
                    <div class="step-text">{text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_disclaimer()

# ============================================================
# DIABETES
# ============================================================

elif selected_disease == "Diabetes":

    render_topbar(
        "Risk Assessment",
        "Diabetes Assessment",
        "Enter the health parameters below to generate a model-estimated risk score.",
    )

    # Clinical-parameters header stays above Gender, while Gender remains
    # outside the form so changing Male/Female immediately refreshes the UI.
    st.markdown(
        """
        <div class="assessment-card" style="margin-bottom: 14px;">
            <div class="form-heading"><span class="medical-plus">✚</span> Clinical Parameters</div>
            <div class="form-description">
                Complete all available fields. The model uses these parameters
                to estimate the diabetes risk category.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"],
    )

    with st.form("diabetes_form"):

        col1, col2 = st.columns(2)

        with col1:
            # Pregnancies is relevant only for female users in this UI.
            # Male users are represented with Pregnancies = 0 for the existing model input.
            if gender == "Female":
                pregnancies = st.number_input(
                    "Pregnancies",
                    min_value=0,
                    max_value=20,
                    value=1,
                )
            else:
                pregnancies = 0

            glucose = st.number_input(
                "Glucose",
                min_value=1.0,
                max_value=300.0,
                value=117.0,
            )

            blood_pressure = st.number_input(
                "Blood Pressure",
                min_value=1.0,
                max_value=200.0,
                value=72.0,
            )

            skin_thickness = st.number_input(
                "Skin Thickness",
                min_value=1.0,
                max_value=100.0,
                value=23.0,
            )

        with col2:
            insulin = st.number_input(
                "Insulin",
                min_value=1.0,
                max_value=1000.0,
                value=30.5,
            )

            bmi = st.number_input(
                "BMI",
                min_value=1.0,
                max_value=80.0,
                value=32.0,
            )

            diabetes_pedigree = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.01,
                max_value=3.0,
                value=0.47,
            )

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=30,
            )

        st.markdown("</div>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "🔍  Assess Diabetes Risk",
            width="stretch",
        )

    if submitted:
        input_data = pd.DataFrame(
            [
                {
                    "Pregnancies": pregnancies,
                    "Glucose": glucose,
                    "BloodPressure": blood_pressure,
                    "SkinThickness": skin_thickness,
                    "Insulin": insulin,
                    "BMI": bmi,
                    "DiabetesPedigreeFunction": diabetes_pedigree,
                    "Age": age,
                }
            ]
        )

        for column in zero_as_missing:
            if input_data.loc[0, column] == 0:
                input_data.loc[0, column] = median_values[column]

        prediction = diabetes_model.predict(input_data)[0]
        probability = diabetes_model.predict_proba(input_data)[0][1]
        risk_percentage = probability * 100

        render_result(prediction, risk_percentage, "Diabetes")
        render_disclaimer()

# ============================================================
# HEART DISEASE
# ============================================================

elif selected_disease == "Heart Disease":

    render_topbar(
        "Risk Assessment",
        "Heart Disease Assessment",
        "Enter cardiovascular-related parameters to generate a model-estimated risk score.",
    )

    with st.form("heart_form"):

        st.markdown(
            """
            <div class="assessment-card">
                <div class="form-heading"><span class="medical-plus">✚</span> Cardiovascular Parameters</div>
                <div class="form-description">
                    Enter the available patient parameters used by the trained
                    heart-disease model.
                </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)

        with col1:
            heart_age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=50,
            )

            sex = st.selectbox(
                "Sex",
                ["Male", "Female"],
            )

            cp = st.selectbox(
                "Chest Pain Type",
                [
                    "typical angina",
                    "atypical angina",
                    "non-anginal",
                    "asymptomatic",
                ],
            )

            trestbps = st.number_input(
                "Resting Blood Pressure",
                min_value=50.0,
                max_value=250.0,
                value=120.0,
            )

            chol = st.number_input(
                "Cholesterol",
                min_value=50.0,
                max_value=700.0,
                value=200.0,
            )

        with col2:
            fbs = st.checkbox("Fasting Blood Sugar > 120 mg/dl")

            restecg = st.selectbox(
                "Resting ECG",
                [
                    "normal",
                    "lv hypertrophy",
                    "st-t abnormality",
                ],
            )

            thalch = st.number_input(
                "Maximum Heart Rate",
                min_value=50.0,
                max_value=250.0,
                value=150.0,
            )

            exang = st.checkbox("Exercise Induced Angina")

            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
            )

        st.markdown("</div>", unsafe_allow_html=True)

        heart_submitted = st.form_submit_button(
            "🔍  Assess Heart Disease Risk",
            width="stretch",
        )

    if heart_submitted:

        heart_input = pd.DataFrame(
            [
                {
                    "age": heart_age,
                    "sex": sex,
                    "cp": cp,
                    "trestbps": trestbps,
                    "chol": chol,
                    "fbs": fbs,
                    "restecg": restecg,
                    "thalch": thalch,
                    "exang": exang,
                    "oldpeak": oldpeak,
                }
            ]
        )

        heart_encoded = heart_preprocessor.transform(heart_input)
        heart_scaled = heart_scaler.transform(heart_encoded)

        heart_prediction = heart_model.predict(heart_scaled)[0]
        heart_probability = heart_model.predict_proba(heart_scaled)[0][1]
        heart_risk_percentage = heart_probability * 100

        render_result(heart_prediction, heart_risk_percentage, "Heart Disease")
        render_disclaimer()

# ============================================================
# LIVER DISEASE
# ============================================================

elif selected_disease == "Liver Disease":

    render_topbar(
        "Risk Assessment",
        "Liver Disease Assessment",
        "Enter liver-related laboratory parameters to generate a model-estimated risk score.",
    )

    with st.form("liver_form"):

        st.markdown(
            """
            <div class="assessment-card">
                <div class="form-heading"><span class="medical-plus">✚</span> Liver Function Parameters</div>
                <div class="form-description">
                    Enter the available laboratory and demographic parameters
                    used by the trained liver-disease model.
                </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)

        with col1:
            liver_age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=40,
            )

            liver_gender = st.selectbox(
                "Gender",
                ["Male", "Female"],
            )

            total_bilirubin = st.number_input(
                "Total Bilirubin",
                min_value=0.0,
                max_value=50.0,
                value=1.0,
            )

            direct_bilirubin = st.number_input(
                "Direct Bilirubin",
                min_value=0.0,
                max_value=30.0,
                value=0.3,
            )

            alkaline_phosphotase = st.number_input(
                "Alkaline Phosphotase",
                min_value=0.0,
                max_value=2000.0,
                value=200.0,
            )

        with col2:
            alamine_aminotransferase = st.number_input(
                "Alamine Aminotransferase",
                min_value=0.0,
                max_value=2000.0,
                value=30.0,
            )

            aspartate_aminotransferase = st.number_input(
                "Aspartate Aminotransferase",
                min_value=0.0,
                max_value=2000.0,
                value=30.0,
            )

            total_proteins = st.number_input(
                "Total Proteins",
                min_value=0.0,
                max_value=15.0,
                value=6.5,
            )

            albumin = st.number_input(
                "Albumin",
                min_value=0.0,
                max_value=10.0,
                value=3.5,
            )

            albumin_globulin_ratio = st.number_input(
                "Albumin and Globulin Ratio",
                min_value=0.0,
                max_value=5.0,
                value=1.0,
            )

        st.markdown("</div>", unsafe_allow_html=True)

        liver_submitted = st.form_submit_button(
            "🔍  Assess Liver Disease Risk",
            width="stretch",
        )

    if liver_submitted:

        liver_input = pd.DataFrame(
            [
                {
                    "Age": liver_age,
                    "Gender": liver_gender,
                    "Total_Bilirubin": total_bilirubin,
                    "Direct_Bilirubin": direct_bilirubin,
                    "Alkaline_Phosphotase": alkaline_phosphotase,
                    "Alamine_Aminotransferase": alamine_aminotransferase,
                    "Aspartate_Aminotransferase": aspartate_aminotransferase,
                    "Total_Protiens": total_proteins,
                    "Albumin": albumin,
                    "Albumin_and_Globulin_Ratio": albumin_globulin_ratio,
                }
            ]
        )

        liver_encoded = liver_preprocessor.transform(liver_input)
        liver_scaled = liver_scaler.transform(liver_encoded)

        liver_prediction = liver_model.predict(liver_scaled)[0]
        liver_probability = liver_model.predict_proba(liver_scaled)[0][1]
        liver_risk_percentage = liver_probability * 100

        render_result(liver_prediction, liver_risk_percentage, "Liver Disease")
        render_disclaimer()

# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif selected_disease == "Model Performance":

    render_topbar(
        "Evaluation Dashboard",
        "Model Performance",
        "Measured results from the test datasets used during model evaluation.",
    )

    performance_data = pd.DataFrame(
        {
            "Disease": ["Diabetes", "Heart Disease", "Liver Disease"],
            "Selected Model": [
                "Random Forest",
                "Logistic Regression",
                "Logistic Regression",
            ],
            "Accuracy": [77.92, 81.52, 73.50],
            "Precision": [72.73, 81.48, 74.07],
            "Recall": [59.26, 86.27, 96.39],
            "F1 Score": [65.31, 83.81, 83.77],
        }
    )

    st.markdown('<div class="section-title">Selected Model Results</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🩸 Diabetes Accuracy", "77.92%")

    with col2:
        st.metric("❤️ Heart Accuracy", "81.52%")

    with col3:
        st.metric("🧪 Liver Accuracy", "73.50%")

    st.markdown('<div class="section-title">📊 Detailed Comparison</div>', unsafe_allow_html=True)

    styled_data = performance_data.style.format(
        {
            "Accuracy": "{:.2f}%",
            "Precision": "{:.2f}%",
            "Recall": "{:.2f}%",
            "F1 Score": "{:.2f}%",
        }
    )

    st.dataframe(
        styled_data,
        width="stretch",
        hide_index=True,
    )

    st.markdown(
        """
        <div class="disclaimer">
            <strong>Evaluation note:</strong> These are the measured
            performance metrics of the selected models on their respective
            test datasets. They should not be interpreted as clinical
            accuracy or medical diagnostic performance.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# ABOUT
# ============================================================

elif selected_disease == "About":

    render_topbar(
        "Project Information",
        "About MediSense",
        "A machine-learning based academic project for preliminary disease risk assessment.",
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="about-card">
                <div class="card-icon">🎯</div>
                <div class="card-title">Project Objective</div>
                <div class="card-text">
                    MediSense demonstrates how supervised machine learning
                    can be applied to preliminary risk assessment across
                    three disease categories: Diabetes, Heart Disease and
                    Liver Disease.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="about-card">
                <div class="card-icon">🤖</div>
                <div class="card-title">Machine Learning</div>
                <div class="card-text">
                    The project evaluates Logistic Regression, Random Forest
                    and Support Vector Machine approaches and integrates a
                    selected model for each disease into the Streamlit application.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">🚀 Future Scope</div>', unsafe_allow_html=True)

    future_items = [
        (
            "📚",
            "More Data",
            "Use larger and more diverse datasets to improve generalization and validation.",
        ),
        (
            "🧠",
            "Advanced Models",
            "Explore hyperparameter tuning, ensemble methods and deep learning techniques.",
        ),
        (
            "💡",
            "Explainable AI",
            "Add feature-importance and explainability techniques to make predictions easier to understand.",
        ),
        (
            "🏥",
            "Healthcare Integration",
            "Explore secure integration with healthcare workflows and professional review systems.",
        ),
        (
            "☁️",
            "Deployment",
            "Deploy the application to a cloud platform with secure access and monitoring.",
        ),
    ]

    # Three cards in the first row and two in the second row for a balanced layout.
    for row_items in (future_items[:3], future_items[3:]):
        future_cols = st.columns(3)
        for col, (icon, title, text) in zip(future_cols, row_items):
            with col:
                st.markdown(
                    f"""
                    <div class="about-card">
                        <div class="card-icon">{icon}</div>
                        <div class="card-title">{title}</div>
                        <div class="card-text">{text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown('<div class="section-title">🛠️ Technology Stack</div>', unsafe_allow_html=True)

    technologies = [
        ("Python", "Core programming language"),
        ("Pandas", "Data processing & analysis"),
        ("scikit-learn", "Machine learning models"),
        ("Joblib", "Model serialization"),
        ("Streamlit", "Interactive web interface"),
    ]

    tech_cols = st.columns(5)
    for col, (name, purpose) in zip(tech_cols, technologies):
        with col:
            st.markdown(
                f"""
                <div class="tech-card">
                    <div class="tech-name">{name}</div>
                    <div class="tech-purpose">{purpose}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_disclaimer()

# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        MediSense • Machine Learning Based Disease Risk Prediction<br>
        Academic Project • Educational Use Only
    </div>
    """,
    unsafe_allow_html=True,
)
