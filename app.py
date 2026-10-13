import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Konfigurasi Halaman
st.set_page_config(page_title="TAS AI - Streamlit & MongoDB", layout="wide")

# Judul Utama
st.title("🤖 Dashboard Machine Learning - TAS AI")
st.write("Aplikasi web interaktif untuk pemrosesan Regresi, Klasifikasi, Clustering, dan MongoDB Integration.")

# Navigasi Tab
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Regresi Linear", 
    "2. Klasifikasi", 
    "3. Clustering", 
    "4. Tambah Data & Retraining", 
    "5. Komentar Publik"
])

# ==========================================
# TAB 1: REGRESI LINEAR
# ==========================================
with tab1:
    st.header("📈 1. Regresi Linear (Dataset Diabetes SKLearn)")
    st.write("Modul ini melatih model Regresi Linear menggunakan dataset Diabetes bawaan dari Scikit-Learn.")
    
    # 1. Load Dataset
    diabetes = load_diabetes(as_frame=True)
    df_reg = diabetes.frame
    
    st.subheader("Preview Dataset")
    st.dataframe(df_reg.head(10))
    
    # 2. Pemisahan Fitur (X) dan Target (y)
    X = df_reg.drop(columns=["target"])
    y = df_reg["target"]
    
    # Slider Pembagian Data Uji
    test_size = st.slider("Pilih Rasio Data Uji (Test Size)", 0.1, 0.5, 0.2, key="reg_split")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    # 3. Pelatihan Model
    model_reg = LinearRegression()
    model_reg.fit(X_train, y_train)
    y_pred = model_reg.predict(X_test)
    
    # 4. Evaluasi Model
    st.subheader("Evaluasi Model")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Mean Squared Error (MSE)", f"{mean_squared_error(y_test, y_pred):.2f}")
    with col2:
        st.metric("R² Score", f"{r2_score(y_test, y_pred):.4f}")
        
    # 5. Visualisasi Scatter Plot
    st.subheader("Visualisasi Nilai Aktual vs Prediksi")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_test, y_pred, alpha=0.6, color="teal", label="Data Uji")
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label="Garis Prediksi Ideal")
    ax.set_xlabel("Nilai Aktual Target")
    ax.set_ylabel("Nilai Prediksi Target")
    ax.legend()
    st.pyplot(fig)

# ==========================================
# TAB LAIN (Placeholder)
# ==========================================
with tab2:
    st.header("2. Klasifikasi")
    st.info("Modul dalam tahap pengembangan.")

with tab3:
    st.header("3. Clustering")
    st.info("Modul dalam tahap pengembangan.")

with tab4:
    st.header("4. Tambah Data & Retraining")
    st.info("Modul dalam tahap pengembangan.")

with tab5:
    st.header("5. Komentar Publik")
    st.info("Modul dalam tahap pengembangan.")