import streamlit as st
import pandas as pd
import joblib
import os

# ======================
# Load artifacts
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "early_screening_rf_model.pkl")
feature_path = os.path.join(BASE_DIR, "feature_columns.pkl")

@st.cache_resource
def load_artifacts():
    model = joblib.load(model_path)
    features = joblib.load(feature_path)
    return model, features

model, feature_columns = load_artifacts()

# ======================
# Page config
# ======================
st.set_page_config(
    page_title="Early Screening – Mild Disease",
    layout="wide"
)

st.title("🩺 Early Screening Dashboard – Mild Disease")
st.caption("Sistem skrining awal berbasis Machine Learning (bukan diagnosis medis)")

# ======================
# Sidebar
# ======================
with st.sidebar:
    st.header("ℹ️ Informasi")
    st.markdown("""
    **Disclaimer**
    - Hasil bersifat indikatif  
    - Bukan pengganti diagnosis dokter  
    - Digunakan untuk skrining awal  

    **Capstone Project**
    - Data Science  
    - Synthetic Patient Dataset  
    """)

# ======================
# Input Gejala
# ======================
st.subheader("📝 Input Gejala Pasien")

symptom_cols = st.columns(3)
user_input = {}

for i, symptom in enumerate(feature_columns):
    col = symptom_cols[i % 3]
    with col:
        user_input[symptom] = st.checkbox(
    symptom.replace("_", " ").title(),
    key=symptom
)

# ======================
# Button
# ======================
if st.button("🔍 Run Early Screening"):

    # ======================
    # Build input dataframe (HARUS sama persis urutan kolom)
    # ======================
    input_df = pd.DataFrame(
        [[int(user_input[col]) for col in feature_columns]],
        columns=feature_columns
    )

    # ======================
    # Prediction
    # ======================
    probs = model.predict_proba(input_df)

    prob_df = pd.DataFrame(
        probs[0],
        index=model.classes_,
        columns=["Probability"]
    ).sort_values("Probability", ascending=False)

    # ======================
    # Risk level function
    # ======================
    def risk_level(p):
        if p >= 0.7:
            return "High Risk"
        elif p >= 0.4:
            return "Medium Risk"
        else:
            return "Low Risk"

    prob_df["Risk Level"] = prob_df["Probability"].apply(risk_level)

    # ======================
    # Output
    # ======================
    st.subheader("📊 Screening Result")

    top_prediction = prob_df.iloc[0]
    st.success(
        f"**Prediksi Utama:** {prob_df.index[0]} "
        f"({top_prediction['Probability']:.2%} – {top_prediction['Risk Level']})"
    )

    st.markdown("### 🔝 Top 3 Possible Diseases")
    st.dataframe(prob_df.head(3))
