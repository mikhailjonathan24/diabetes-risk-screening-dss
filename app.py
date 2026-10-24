import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from sklearn.datasets import load_diabetes, load_iris, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix
from pymongo import MongoClient

# --- BYPASS DNS KHUSUS STREAMLIT ---
import dns.resolver
dns.resolver.default_resolver = dns.resolver.Resolver(configure=False)
dns.resolver.default_resolver.nameservers = ['8.8.8.8', '1.1.1.1']
# ---------------------------------------------------------------------

# Connection String MongoDB Atlas
MONGO_URI = "mongodb+srv://672023242_db_user:ViXPGHDjqMupdWsr@cluster0.s2wbiir.mongodb.net/?retryWrites=true&w=majority"

@st.cache_resource
def get_mongo_client():
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        return client
    except Exception as e:
        st.error(f"⚠️ Detail Error Koneksi: {e}")
        return None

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
# TAB 4: TAMBAH DATA & RETRAINING (MONGODB)
# ==========================================
with tab4:
    st.header("📥 4. Tambah Data & Retrain Model (MongoDB Integration)")
    st.write("Masukkan sampel data Bunga Iris baru untuk disimpan ke MongoDB Atlas dan melatih ulang model secara otomatis.")

    # 1. Form Input Data Baru
    with st.form("form_tambah_data"):
        st.subheader("Form Input Sampel Baru")
        col1, col2 = st.columns(2)
        
        with col1:
            sepal_length = st.number_input("Sepal Length (cm)", min_value=0.1, max_value=10.0, value=5.1, step=0.1)
            sepal_width = st.number_input("Sepal Width (cm)", min_value=0.1, max_value=10.0, value=3.5, step=0.1)
        
        with col2:
            petal_length = st.number_input("Petal Length (cm)", min_value=0.1, max_value=10.0, value=1.4, step=0.1)
            petal_width = st.number_input("Petal Width (cm)", min_value=0.1, max_value=10.0, value=0.2, step=0.1)
        
        target_species = st.selectbox("Spesies Target", options=[0, 1, 2], format_func=lambda x: ["Setosa", "Versicolor", "Virginica"][x])
        
        btn_submit = st.form_submit_button("Simpan ke MongoDB & Retrain Model")

    # 2. Proses Simpan & Retrain
    client = get_mongo_client()
    
    if client:
        db = client["tas_ai_db"]
        collection = db["iris_custom"]

        if btn_submit:
            new_doc = {
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width,
                "target": int(target_species)
            }
            collection.insert_one(new_doc)
            st.success("✅ Data baru berhasil disimpan ke MongoDB Atlas!")

        # 3. Ambil Data Bawaan + Data Tambahan dari MongoDB
        iris_data = load_iris()
        df_base = pd.DataFrame(iris_data.data, columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])
        df_base['target'] = iris_data.target

        # Load data tambahan dari database MongoDB
        custom_data = list(collection.find({}, {"_id": 0}))
        if custom_data:
            df_custom = pd.DataFrame(custom_data)
            df_full = pd.concat([df_base, df_custom], ignore_index=True)
        else:
            df_full = df_base.copy()

        # 4. Ringkasan Status Dataset
        st.divider()
        st.subheader("📊 Status Dataset & Retraining")
        st.write(f"- Jumlah Data Original (Scikit-Learn): **150**")
        st.write(f"- Jumlah Data Tambahan di MongoDB: **{len(custom_data)}**")
        st.write(f"- Total Dataset Latih Saat Ini: **{len(df_full)}**")

        # 5. Process Retraining Model
        X_retrain = df_full[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
        y_retrain = df_full['target']
        
        X_train_rt, X_test_rt, y_train_rt, y_test_rt = train_test_split(X_retrain, y_retrain, test_size=0.2, random_state=42)
        model_retrain = RandomForestClassifier(n_estimators=50, random_state=42)
        model_retrain.fit(X_train_rt, y_train_rt)
        
        acc_retrain = accuracy_score(y_test_rt, model_retrain.predict(X_test_rt))
        st.metric(label="Akurasi Model Setelah Retrain", value=f"{acc_retrain * 100:.2f}%")
        
        if custom_data:
            st.subheader("📋 Sampel Data Tambahan dari MongoDB")
            st.dataframe(pd.DataFrame(custom_data).tail(5), use_container_width=True)

    else:
        st.error("❌ Gagal terhubung ke MongoDB Atlas. Pastikan koneksi internet stabil.")

# ==========================================
# TAB 5: KOMENTAR PUBLIK (MONGODB INTEGRATION)
# ==========================================
with tab5:
    st.header("💬 5. Komentar & Ulasan Publik")
    st.write("Berikan masukan, saran, atau komentar Anda mengenai Dashboard Machine Learning ini. Data akan tersimpan di MongoDB Atlas.")

    client = get_mongo_client()

    if client:
        db = client["tas_ai_db"]
        comments_col = db["komentar"]

        # Form Input Komentar Baru
        with st.form("form_komentar"):
            st.subheader("Tulis Ulasan Anda")
            col_k1, col_k2 = st.columns(2)
            
            with col_k1:
                nama_pengirim = st.text_input("Nama Lengkap", placeholder="Masukkan nama Anda...")
            with col_k2:
                email_pengirim = st.text_input("Email (Opsional)", placeholder="contoh@email.com")
                
            rating = st.select_slider("Rating Kepuasan Dashboard", options=["⭐", "⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐"], value="⭐⭐⭐⭐⭐")
            pesan_komentar = st.text_area("Pesan Komentar / Masukan", placeholder="Tuliskan ulasan atau saran Anda di sini...", height=100)
            
            btn_kirim = st.form_submit_button("Kirim Ulasan")

        if btn_kirim:
            if nama_pengirim.strip() == "" or pesan_komentar.strip() == "":
                st.warning("⚠️ Mohon lengkapi Nama dan Pesan Komentar sebelum mengirim!")
            else:
                doc_comment = {
                    "nama": nama_pengirim,
                    "email": email_pengirim,
                    "rating": rating,
                    "pesan": pesan_komentar,
                    "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                comments_col.insert_one(doc_comment)
                st.success("🎉 Terima kasih! Ulasan Anda telah berhasil tersimpan.")

        # Tampilkan Daftar Komentar Publik
        st.divider()
        st.subheader("📋 Ulasan Pengguna Terbaru")
        
        list_komentar = list(comments_col.find({}, {"_id": 0}).sort("waktu", -1))
        
        if list_komentar:
            st.write(f"Total Ulasan Masuk: **{len(list_komentar)}**")
            for item in list_komentar:
                with st.chat_message("user"):
                    st.write(f"**{item.get('nama', 'Anonim')}** {item.get('rating', '')} — *{item.get('waktu', '')}*")
                    st.write(f"{item.get('pesan', '')}")
        else:
            st.info("Belum ada ulasan publik. Jadilah yang pertama memberikan komentar!")

    else:
        st.error("❌ Gagal terhubung ke MongoDB Atlas.")