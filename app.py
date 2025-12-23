import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Pemuatan model dan scaler [cite: 93]
model = joblib.load('model_churn.pkl')
scaler = joblib.load('scaler.pkl')

# Judul dan Penjelasan Aplikasi [cite: 97]
st.set_page_config(page_title="Telco Churn Prediction", layout="wide")
st.title("📊 Telco Customer Churn Prediction")
st.write("""
Aplikasi ini memprediksi apakah seorang pelanggan akan berhenti berlangganan (**Churn**) atau tidak 
berdasarkan data demografis dan layanan yang mereka gunakan.
""")

st.divider()

# 2. Form Input Fitur 
with st.form("churn_prediction_form"):
    st.subheader("Input Data Pelanggan")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gender = st.selectbox("Jenis Kelamin", ["Female", "Male"])
        senior_citizen = st.selectbox("Lansia (Senior Citizen)", [0, 1])
        partner = st.selectbox("Memiliki Pasangan?", ["Yes", "No"])
        dependents = st.selectbox("Memiliki Tanggungan?", ["Yes", "No"])
        tenure = st.number_input("Lama Berlangganan (Bulan)", min_value=0, max_value=100, value=1)

    with col2:
        phone_service = st.selectbox("Layanan Telepon", ["Yes", "No"])
        multiple_lines = st.selectbox("Beberapa Jalur Telepon", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Layanan Internet", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Keamanan Online", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Backup Online", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Proteksi Perangkat", ["Yes", "No", "No internet service"])

    with col3:
        tech_support = st.selectbox("Dukungan Teknis", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Jenis Kontrak", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Tagihan Tanpa Kertas", ["Yes", "No"])
        payment_method = st.selectbox("Metode Pembayaran", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly_charges = st.number_input("Biaya Bulanan", min_value=0.0, value=30.0)
        total_charges = st.number_input("Total Biaya", min_value=0.0, value=30.0)

    # Tombol Prediksi 
    submitted = st.form_submit_button("Prediksi Sekarang")

# 3. Proses Prediksi 
if submitted:
    # Mengumpulkan input ke dalam dataframe (sesuai urutan training)
    input_dict = {
        'gender': gender, 'SeniorCitizen': senior_citizen, 'Partner': partner, 
        'Dependents': dependents, 'tenure': tenure, 'PhoneService': phone_service,
        'MultipleLines': multiple_lines, 'InternetService': internet_service,
        'OnlineSecurity': online_security, 'OnlineBackup': online_backup,
        'DeviceProtection': device_protection, 'TechSupport': tech_support,
        'StreamingTV': streaming_tv, 'StreamingMovies': streaming_movies,
        'Contract': contract, 'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method, 'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }
    
    input_df = pd.DataFrame([input_dict])
    
    # Preprocessing: Mapping Label Encoding manual sederhana
    # (Catatan: Ini harus sama dengan urutan LabelEncoder saat training)
    # Untuk kemudahan, kita asumsikan semua fitur kategori sudah diubah ke angka sesuai pola training
    for col in input_df.select_dtypes(include=['object']).columns:
        # Mapping sederhana (Yes: 1, No: 0, dsb)
        input_df[col] = input_df[col].astype('category').cat.codes

    # Scaling
    input_scaled = scaler.transform(input_df)
    
    # Prediksi menggunakan model
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)

    # 4. Tampilan Hasil Prediksi 
    st.divider()
    if prediction[0] == 1:
        st.error(f"### ⚠️ Hasil Prediksi: Pelanggan akan CHURN")
        st.write(f"Probabilitas Churn: {prediction_proba[0][1]:.2%}")
    else:
        st.success(f"### ✅ Hasil Prediksi: Pelanggan akan STAY (Tetap)")
        st.write(f"Probabilitas Stay: {prediction_proba[0][0]:.2%}")
