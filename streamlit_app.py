import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "Belajar Klasifikasi Sistem Pemeriksaan Risiko Stroke",
	page_icon="🧠",
    layout="wide"
)

# load ini untuk memanggil model
model = joblib.load("model_klasifikasi_screening_stroke.joblib")

st.title("🧠 Belajar Klasifikasi Sistem Pemeriksaan Risiko Stroke Dengan Algoritma Random Forest dan SMOTE untuk imbalance data")
st.markdown("Aplikasi machine learning ini akurasi 57%, precision stroke 9%, dan recall stroke 86%.")
st.write("Precision stroke ini lebih rendah dari recall stroke karena pakai threshold, Accuracy turun karena banyak FP, alasan pakai threshold yaitu data imbalance 95% tidak stroke, dan 5% stroke.")
st.write("Ini normal di medical case karena lebih banyak recall, agar bisa menangkap banyak stroke dari pada terlewat. karena tujuannya untuk mengukur seberapa besar RISIKO stroke")
st.write("""
Maka dari itu aplikasi ini digunakan untuk **screening risiko stroke** berbasis Machine Learning.  
⚠️ **Bukan alat diagnosis medis.**
""")

st.info("""
📌 **Interpretasi Hasil**
- Risiko Tinggi → lakukan pemeriksaan medis lanjutan
- Risiko Rendah → tetap pantau faktor risiko
""")

st.caption("Threshold klasifikasi: 0.30 atau 30% (prioritas menangkap kasus stroke)")

st.divider()

gender = st.selectbox("Jenis Kelamin", ["Laki-Laki", "Perempuan"])
gender = "Male" if gender == "Laki-Laki" else "Female"

age = st.number_input(
    "Umur",
    min_value=0,
    value=30
)

hypertension = st.pills("Hipertensi",["Iya", "Tidak"],default="Iya")
hypertension = 1 if hypertension == "Iya" else 0

heart_disease = st.pills("Penyakit Jantung",["Iya", "Tidak"],default="Iya")
heart_disease = 1 if heart_disease == "Iya" else 0

ever_married = st.pills("Pernah Menikah",["Iya", "Tidak"],default="Iya")
ever_married = "Yes" if ever_married == "Iya" else "No"

avg_glucose_level = st.number_input(
    "Kadar Glukosa Rata-Rata Dalam Darah",
)

bmi = st.number_input(
    "BMI",
)

smoking_status = st.selectbox("Status Merokok", ["Pernah Merokok", "Tidak Pernah Merokok", "Merokok", "Tidak Diketahui"])
if smoking_status == "Pernah Merokok":
    smoking_status = "formerly smoked"
elif smoking_status == "Tidak Pernah Merokok":
    smoking_status = "never smoked"
elif smoking_status == "Merokok":
    smoking_status = "smokes"
else:
    smoking_status = "Unknown"

# PREDIKSI
if st.button("🔍 Prediksi Risiko Stroke", use_container_width=True):

    data_input = pd.DataFrame({
        "gender": [gender],
        "age": [age],
        "hypertension": [hypertension],
        "heart_disease": [heart_disease],
        "ever_married": [ever_married],
        "avg_glucose_level": [avg_glucose_level],
        "bmi": [bmi],
        "smoking_status": [smoking_status]
    })

    with st.spinner("Menganalisis risiko stroke..."):
        prob = model.predict_proba(data_input)[0][1]
        threshold = 0.30
        pred = int(prob >= threshold)

    st.subheader("🧠 Hasil Screening Risiko Stroke")

    st.write(f"**Probabilitas Stroke:** {prob*100:.2f}%")
    st.write(f"**Threshold:** {threshold*100:.0f}%")

    if pred == 1:
        st.error("⚠️ **HASIL: BERISIKO STROKE**\n\nDisarankan melakukan pemeriksaan medis lanjutan.")
    else:
        st.success("✅ **HASIL: RISIKO RENDAH**\n\nTetap jaga pola hidup sehat.")

    st.snow()


st.divider()
st.caption("Dibuat dengan 🧠 oleh **Akbar Hervansyah**")

