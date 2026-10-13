import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes, load_iris, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix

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
    
    diabetes = load_diabetes(as_frame=True)
    df_reg = diabetes.frame
    
    st.subheader("Preview Dataset")
    st.dataframe(df_reg.head(10))
    
    X_reg = df_reg.drop(columns=["target"])
    y_reg = df_reg["target"]
    
    test_size_reg = st.slider("Pilih Rasio Data Uji (Test Size)", 0.1, 0.5, 0.2, key="reg_split")
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=test_size_reg, random_state=42)
    
    model_reg = LinearRegression()
    model_reg.fit(X_train_r, y_train_r)
    y_pred_r = model_reg.predict(X_test_r)
    
    st.subheader("Evaluasi Model")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Mean Squared Error (MSE)", f"{mean_squared_error(y_test_r, y_pred_r):.2f}")
    with col2:
        st.metric("R² Score", f"{r2_score(y_test_r, y_pred_r):.4f}")
        
    st.subheader("Visualisasi Nilai Aktual vs Prediksi")
    fig1, ax1 = plt.subplots(figsize=(7, 4))
    ax1.scatter(y_test_r, y_pred_r, alpha=0.6, color="teal", label="Data Uji")
    ax1.plot([y_test_r.min(), y_test_r.max()], [y_test_r.min(), y_test_r.max()], 'r--', lw=2, label="Garis Prediksi Ideal")
    ax1.set_xlabel("Nilai Aktual Target")
    ax1.set_ylabel("Nilai Prediksi Target")
    ax1.legend()
    st.pyplot(fig1)

# ==========================================
# TAB 2: KLASIFIKASI
# ==========================================
with tab2:
    st.header("🌺 2. Klasifikasi Bunga Iris (Random Forest)")
    st.write("Modul ini memprediksi spesies bunga Iris menggunakan algoritma Random Forest Classifier.")
    
    iris = load_iris(as_frame=True)
    df_cls = iris.frame
    
    st.subheader("Preview Dataset Iris")
    st.dataframe(df_cls.head(10))
    
    X_cls = iris.data
    y_cls = iris.target
    
    col_param1, col_param2 = st.columns(2)
    with col_param1:
        n_trees = st.slider("Jumlah Pohon (n_estimators)", 10, 100, 50, step=10, key="cls_trees")
    with col_param2:
        test_size_cls = st.slider("Rasio Data Uji (Test Size)", 0.1, 0.5, 0.2, key="cls_split")
        
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cls, y_cls, test_size=test_size_cls, random_state=42)
    
    model_cls = RandomForestClassifier(n_estimators=n_trees, random_state=42)
    model_cls.fit(X_train_c, y_train_c)
    y_pred_c = model_cls.predict(X_test_c)
    
    acc = accuracy_score(y_test_c, y_pred_c)
    st.subheader("Evaluasi Model")
    st.metric("Tingkat Akurasi Model", f"{acc * 100:.2f}%")
    
    col_cm, col_form = st.columns([1, 1])
    with col_cm:
        st.write("**Matriks Evaluasi (Confusion Matrix)**")
        cm = confusion_matrix(y_test_c, y_pred_c)
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                    xticklabels=iris.target_names, 
                    yticklabels=iris.target_names, ax=ax2)
        ax2.set_xlabel("Prediksi Model")
        ax2.set_ylabel("Kelas Aktual")
        st.pyplot(fig2)
        
    with col_form:
        st.write("**Uji Prediksi Data Baru**")
        sl = st.number_input("Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.1)
        sw = st.number_input("Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.5)
        pl = st.number_input("Petal Length (cm)", min_value=1.0, max_value=7.0, value=1.4)
        pw = st.number_input("Petal Width (cm)", min_value=0.1, max_value=2.5, value=0.2)
        
        if st.button("Prediksi Spesies"):
            input_data = [[sl, sw, pl, pw]]
            res = model_cls.predict(input_data)[0]
            st.success(f"Hasil Prediksi Spesies: **{iris.target_names[res].upper()}**")

# ==========================================
# TAB 3: CLUSTERING
# ==========================================
with tab3:
    st.header("🎯 3. Clustering Data (K-Means)")
    st.write("Modul ini mengelompokkan titik data secara otomatis tanpa label menggunakan algoritma K-Means.")
    
    col_cl1, col_cl2 = st.columns(2)
    with col_cl1:
        n_clusters = st.slider("Pilih Jumlah Cluster (k)", min_value=2, max_value=6, value=3, key="k_val")
    with col_cl2:
        n_samples = st.slider("Jumlah Sampel Data", min_value=100, max_value=500, value=300, step=50, key="sample_val")
        
    X_cluster, _ = make_blobs(n_samples=n_samples, centers=4, cluster_std=0.8, random_state=42)
    df_cluster = pd.DataFrame(X_cluster, columns=["Fitur_X", "Fitur_Y"])
    
    st.subheader("Preview Data Sintetis")
    st.dataframe(df_cluster.head(10))
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_cluster)
    centroids = kmeans.cluster_centers_
    
    st.subheader("Evaluasi Clustering")
    st.metric("Nilai Inertia (SSE)", f"{kmeans.inertia_:.2f}")
    
    st.subheader("Plot Visualisasi Cluster & Centroid")
    fig3, ax3 = plt.subplots(figsize=(7, 4.5))
    scatter = ax3.scatter(X_cluster[:, 0], X_cluster[:, 1], c=labels, cmap="viridis", alpha=0.7, edgecolors="k")
    ax3.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=200, label="Centroid (Pusat Cluster)")
    ax3.set_xlabel("Fitur X")
    ax3.set_ylabel("Fitur Y")
    ax3.set_title(f"Pengelompokan Data dengan k = {n_clusters}")
    ax3.legend()
    st.pyplot(fig3)

# ==========================================
# TAB LAIN (Placeholder)
# ==========================================
with tab4:
    st.header("4. Tambah Data & Retraining")
    st.info("Modul dalam tahap pengembangan.")

with tab5:
    st.header("5. Komentar Publik")
    st.info("Modul dalam tahap pengembangan.")