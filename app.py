import streamlit as st
import pandas as pd
import pickle

# Judul aplikasi
st.set_page_config(page_title="Prediksi Risiko Stroke", page_icon="🧠", layout="centered")
st.title("🧠 Prediksi Risiko Stroke")
st.write("Masukkan data berikut untuk memprediksi risiko stroke menggunakan model SVM.")

# Load model
with open("svm_stroke_model.pkl", "rb") as file:
    model = pickle.load(file)

# Form input
with st.form("stroke_form"):
    age = st.number_input("Umur", min_value=1, max_value=120, value=30)
    hypertension = st.selectbox("Hipertensi", ["Tidak", "Ya"])
    heart_disease = st.selectbox("Penyakit Jantung", ["Tidak", "Ya"])
    avg_glucose_level = st.number_input("Rata-rata Kadar Glukosa", min_value=50.0, max_value=300.0, value=100.0)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=22.0)
    gender = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
    ever_married = st.selectbox("Pernah Menikah", ["Tidak", "Ya"])
    work_type = st.selectbox("Jenis Pekerjaan", ["Pekerja Kantoran", "Pekerja Lapangan", "Wiraswasta", "Tidak Bekerja"])
    residence_type = st.selectbox("Tipe Tempat Tinggal", ["Urban", "Rural"])
    
    submitted = st.form_submit_button("Prediksi")

# Mapping input ke format model
if submitted:
    # Konversi kategori ke angka (sesuai preprocessing model)
    gender_map = {"Laki-laki": 1, "Perempuan": 0}
    married_map = {"Tidak": 0, "Ya": 1}
    hypertension_map = {"Tidak": 0, "Ya": 1}
    heart_disease_map = {"Tidak": 0, "Ya": 1}
    work_map = {
        "Pekerja Kantoran": 0,
        "Pekerja Lapangan": 1,
        "Wiraswasta": 2,
        "Tidak Bekerja": 3
    }
    residence_map = {"Urban": 1, "Rural": 0}

    data = pd.DataFrame([[
        gender_map[gender],
        married_map[ever_married],
        work_map[work_type],
        residence_map[residence_type],
        hypertension_map[hypertension],
        heart_disease_map[heart_disease],
        age,
        avg_glucose_level,
        bmi
    ]], columns=[
        "gender", "ever_married", "work_type", "Residence_type", 
        "hypertension", "heart_disease", "age", 
        "avg_glucose_level", "bmi"
    ])

    # Prediksi
    prediction = model.predict(data)[0]
    if prediction == 1:
        st.error("⚠️ Hasil: Berisiko Stroke")
    else:
        st.success("✅ Hasil: Tidak Berisiko Stroke")
