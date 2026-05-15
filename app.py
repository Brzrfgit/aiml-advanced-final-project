import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.preprocessing import FunctionTransformer # Tambahkan import ini

# --- 1. DEFINISI FUNGSI KUSTOM (WAJIB ADA) ---
# Fungsi ini harus identik dengan yang ada di notebook saat training
def bin_time_of_day(X):
    X = pd.DataFrame(X).copy()
    bins = [-1, 6, 12, 18, 24]
    labels = ['Malam_DiniHari', 'Pagi', 'Siang_Sore', 'Malam']
    return pd.cut(X.iloc[:, 0], bins=bins, labels=labels).astype(str).to_frame()

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Taxi Fare Predictor | Group 3",
    page_icon="🚖",
    layout="centered"
)

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    # Sekarang saat joblib memuat model, ia akan menemukan fungsi 'bin_time_of_day' di atas
    return joblib.load("model.joblib")

model = load_model()

# ... (Sisa kode Streamlit Anda di bawah tetap sama) ...

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ffca28;
        color: black;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #fbc02d;
        color: black;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- HEADER ---
st.title("🚖 Taxi Fare Prediction AI")
st.markdown("""
    Selamat datang di aplikasi **Upfront Pricing Estimator**. 
    Masukkan detail perjalanan Anda di bawah ini untuk melihat estimasi tarif sebelum memesan.
    """)
st.divider()

# --- INPUT FORM ---
with st.container():
    col1, col2 = st.columns(2)
    
    with col1:
        trip_distance = st.number_input("Jarak Perjalanan (Mil)", min_value=0.1, max_value=100.0, value=5.0, step=0.1)
        pickup_id = st.number_input("ID Lokasi Penjemputan", min_value=1, max_value=300, value=262)
        dropoff_id = st.number_input("ID Lokasi Tujuan", min_value=1, max_value=300, value=236)

    with col2:
        # Mapping hari untuk user-friendly interface
        day_mapping = {
            "Senin": 0, "Selasa": 1, "Rabu": 2, "Kamis": 3, 
            "Jumat": 4, "Sabtu": 5, "Minggu": 6
        }
        selected_day = st.selectbox("Hari Perjalanan", options=list(day_mapping.keys()))
        day_of_week = day_mapping[selected_day]
        
        hour_of_day = st.slider("Jam Penjemputan", 0, 23, 14)

# --- PREDICTION LOGIC ---
st.markdown("<br>", unsafe_allow_html=True)
if st.button("CEK ESTIMASI HARGA"):
    # Menyiapkan data input sesuai format dataframe di notebook
    input_data = pd.DataFrame({
        'trip_distance': [trip_distance],
        'hour_of_day': [hour_of_day],
        'pickup_location_id': [pickup_id],
        'dropoff_location_id': [dropoff_id],
        'day_of_week': [day_of_week]
    })

    try:
        # Melakukan prediksi
        prediction = model.predict(input_data)[0]
        
        # Menampilkan hasil
        st.markdown(f"""
            <div class="result-card">
                <h3 style="color: #555;">Estimasi Tarif Perjalanan</h3>
                <h1 style="color: #2e7d32;">${prediction:.2f}</h1>
                <p style="color: #888;">*Harga di atas adalah estimasi dasar sebelum pajak dan biaya tol.</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Memberikan tips berdasarkan jam
        if 7 <= hour_of_day <= 9 or 16 <= hour_of_day <= 19:
            st.warning("⚠️ Saat ini sedang jam sibuk (*Rush Hour*). Perjalanan mungkin memakan waktu lebih lama.")
            
    except Exception as e:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")

# --- FOOTER ---
st.divider()
st.markdown("""
    **Kelompok 3 - AI/ML Advanced** *Danish, Addin, Azvar, Faiqul, Zaky, Azwar, Bariza, Daffa*
    """)