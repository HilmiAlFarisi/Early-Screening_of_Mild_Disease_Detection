import streamlit as st
import pandas as pd
import joblib
import google.generativeai as genai  # Library untuk Gemini
import os

# ======================
# Konfigurasi LLM Gemini
# ======================
# Ambil API Key dari secrets
api_key = st.secrets.get("GOOGLE_API_KEY")

if api_key:
    try:
        # Konfigurasi SDK
        genai.configure(api_key=api_key)
        
        # Inisialisasi model Gemini
        llm_model = genai.GenerativeModel('gemini-2.5-flash')
               
    except Exception as e:
        st.error(f"Gagal mengonfigurasi Gemini: {e}")
else:
    st.error("API Key Gemini tidak ditemukan. Pastikan sudah ada di file .streamlit/secrets.toml")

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
st.caption("Sistem skrining awal berbasis Machine Learning & Generative AI")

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
# Button & Logic
# ======================
if st.button("🔍 Jalankan Skrining Awal"):

    # Build input dataframe
    input_df = pd.DataFrame(
        [[int(user_input[col]) for col in feature_columns]],
        columns=feature_columns
    )

    # Prediksi ML
    probs = model.predict_proba(input_df)
    prob_df = pd.DataFrame(
        probs[0],
        index=model.classes_,
        columns=["Probability"]
    ).sort_values("Probability", ascending=False)

    # Risk level function
    def risk_level(p):
        if p >= 0.7: return "Risiko Tinggi"
        elif p >= 0.4: return "Risiko Sedang"
        else: return "Risiko Rendah"

    prob_df["Risk Level"] = prob_df["Probability"].apply(risk_level)

    # Tampilkan Hasil Utama ML
    st.subheader("📊 Hasil Skrining Utama")
    top_prediction = prob_df.index[0]
    top_prob = prob_df.iloc[0]['Probability']
    top_risk = prob_df.iloc[0]['Risk Level']

    st.success(
        f"**Prediksi Utama:** {top_prediction} "
        f"({top_prob:.2%} – {top_risk})"
    )

    # ==========================================
    # INTEGRASI LLM GEMINI UNTUK REKOMENDASI
    # ==========================================
    st.divider()
    st.subheader("🤖 Asisten AI: Analisis & Saran")

    # Ambil daftar gejala yang dicentang user untuk konteks AI
    gejala_terdeteksi = [s.replace("_", " ") for s, v in user_input.items() if v]
    gejala_str = ", ".join(gejala_terdeteksi)

    with st.spinner("Asisten AI sedang menyusun rekomendasi..."):
        try:
            # Membuat instruksi (Prompt)
            prompt = f"""
            Anda adalah asisten kesehatan AI yang empati. 
            Pasien memiliki gejala berikut: {gejala_str}.
            Hasil prediksi model Machine Learning menunjukkan kemungkinan: {top_prediction} dengan probabilitas {top_prob:.2%}.

            Tugas Anda:
            1. Jelaskan secara singkat apa itu {top_prediction} dengan bahasa yang mudah dipahami.
            2. Berikan 3 saran tindakan awal atau perubahan gaya hidup yang relevan.
            3. Beritahu kapan pasien harus segera mencari bantuan medis profesional.
            
            Gunakan Bahasa Indonesia. Akhiri dengan peringatan bahwa ini bukan diagnosa medis resmi.
            """

            # Memanggil Gemini API
            response = llm_model.generate_content(prompt)
            
            # Tampilkan Jawaban AI
            st.markdown(response.text)

        except Exception as e:
            st.error(f"Gagal menghubungi AI: {e}")

    # Tampilkan Tabel Probabilitas di bawah
    st.divider()
    st.markdown("### 🔝 Top 3 Penyakit Terdeteksi")
    st.dataframe(prob_df.head(3))
