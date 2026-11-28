import html
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pymongo import MongoClient
from sklearn.cluster import KMeans
from sklearn.datasets import load_diabetes, load_iris, make_blobs
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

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
st.set_page_config(
    page_title="TAS AI - Streamlit & MongoDB",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CUSTOM CSS MODERN, BERWARNA & NON-SCROLL PAGE
# ==========================================
st.markdown(
    """
    <style>
        /* Nonaktifkan scroll vertikal hanya pada layar desktop */
        @media (min-width: 992px) {
            html,
            body,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {
                height: 100vh !important;
                max-height: 100vh !important;
                overflow: hidden !important;
            }
        }

        /* Aktifkan scroll vertikal yang nyaman pada tampilan HP / tablet */
        @media (max-width: 991px) {
            html,
            body,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {
                height: auto !important;
                max-height: none !important;
                overflow-y: auto !important;
                overflow-x: hidden !important;
                -webkit-overflow-scrolling: touch;
            }
            .block-container {
                padding-bottom: 2.5rem !important;
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }
        }

        [data-testid="stHeader"] {
            background: transparent;
            height: 2.2rem;
        }

        /* Layout container utama dibuat ringkas agar muat 1 layar di desktop */
        .block-container {
            padding-top: 1.9rem;
            padding-bottom: 0.5rem;
            padding-left: 1.8rem;
            padding-right: 1.8rem;
            max-width: 100%;
        }

        /* Hero Header Banner (Compact) */
        .hero-banner {
            background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #0EA5E9 100%);
            padding: 0.95rem 1.5rem;
            border-radius: 14px;
            color: #FFFFFF;
            box-shadow: 0 8px 20px -5px rgba(79, 70, 229, 0.30);
            margin-bottom: 0.75rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.6rem;
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0.2rem 0 0 0;
            font-size: 0.86rem;
            color: rgba(255, 255, 255, 0.92);
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.3);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            color: #FFFFFF;
        }

        /* Heading lebih rapat */
        h2 {
            font-size: 1.3rem !important;
            margin-top: 0.1rem !important;
            margin-bottom: 0.2rem !important;
            padding-top: 0 !important;
        }
        h3 {
            font-size: 1.02rem !important;
            margin-top: 0.25rem !important;
            margin-bottom: 0.35rem !important;
        }

        /* Metric Card Styling */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #4F46E5;
            border-radius: 10px;
            padding: 0.6rem 0.9rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
        }
        [data-testid="stMetricLabel"] {
            font-weight: 600;
            color: #475569;
            font-size: 0.8rem;
        }
        [data-testid="stMetricValue"] {
            font-weight: 700;
            color: #1E1B4B;
            font-size: 1.35rem;
        }

        /* Sidebar Navigation Radio Styling */
        [data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.35rem;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: #FFFFFF;
            border: 1px solid #E0E7FF;
            border-radius: 10px;
            padding: 0.45rem 0.75rem;
            width: 100%;
            margin: 0;
            cursor: pointer;
            transition: all 0.15s ease;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: #EEF2FF;
            border-color: #6366F1;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%);
            border-color: #4F46E5;
            box-shadow: 0 4px 10px rgba(79, 70, 229, 0.28);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }

        /* Form & Surface Containers */
        [data-testid="stForm"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        }

        /* Buttons */
        div.stButton > button,
        div.stFormSubmitButton > button {
            background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            padding: 0.45rem 1.1rem;
            font-weight: 600;
            box-shadow: 0 4px 10px rgba(79, 70, 229, 0.25);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button:hover,
        div.stFormSubmitButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35);
            color: #FFFFFF;
        }

        /* Section Card Info */
        .section-subtitle {
            color: #475569;
            font-size: 0.88rem;
            margin-top: -0.15rem;
            margin-bottom: 0.65rem;
        }

        /* Sidebar Cards & Badges */
        .sidebar-card {
            background: #FFFFFF;
            border: 1px solid #E0E7FF;
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .sidebar-card h4 {
            margin: 0 0 0.35rem 0;
            color: #312E81;
            font-size: 0.9rem;
            font-weight: 700;
        }
        .sidebar-card p {
            margin: 0.15rem 0;
            font-size: 0.8rem;
            color: #334155;
            line-height: 1.35;
        }
        .status-badge-ok {
            display: inline-block;
            background-color: #DCFCE7;
            color: #166534;
            border: 1px solid #86EFAC;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .status-badge-err {
            display: inline-block;
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FCA5A5;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 700;
        }

        /* Comment Card (Tab 5) */
        .comment-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0EA5E9;
            border-radius: 10px;
            padding: 0.7rem 0.95rem;
            margin-bottom: 0.6rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .comment-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-bottom: 0.3rem;
        }
        .comment-author {
            font-weight: 700;
            color: #0F172A;
            font-size: 0.9rem;
        }
        .comment-meta {
            font-size: 0.76rem;
            color: #64748B;
        }
        .comment-rating {
            background: #EEF2FF;
            color: #4338CA;
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            font-size: 0.76rem;
            font-weight: 600;
        }
        .comment-body {
            color: #334155;
            font-size: 0.86rem;
            line-height: 1.4;
            margin: 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# SIDEBAR INFORMATIF & NAVIGASI KIRI
# ==========================================
mongo_client = get_mongo_client()

menu_options = [
    "📈 1. Regresi Linear",
    "🌺 2. Klasifikasi",
    "🎯 3. Clustering",
    "📥 4. Tambah Data & Retraining",
    "💬 5. Komentar Publik",
]

with st.sidebar:
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #4F46E5, #0EA5E9); padding: 0.8rem 1rem; border-radius: 12px; color: white; margin-bottom: 0.75rem;">
            <div style="font-size: 1.05rem; font-weight: 800;">🤖 Dashboard ML - TAS AI</div>
            <div style="font-size: 0.78rem; opacity: 0.92;">Interactive Machine Learning & MongoDB Atlas</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-card">
            <h4>👤 Identitas Proyek</h4>
            <p><strong>Nama:</strong> Mikhail Jonathan Maxdrian Paendong</p>
            <p><strong>NIM:</strong> 672023242</p>
            <p><strong>Prodi:</strong> Teknik Informatika - FTI UKSW</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**🗄️ Status MongoDB Atlas**")
    if mongo_client:
        st.markdown('<span class="status-badge-ok">🟢 Terhubung ke MongoDB Atlas</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge-err">🔴 Koneksi MongoDB Gagal</span>', unsafe_allow_html=True)

    st.markdown('<div style="margin-top: 0.75rem;"><strong>🧭 Navigasi Modul</strong></div>', unsafe_allow_html=True)
    selected_menu = st.radio(
        "Pilih Modul",
        menu_options,
        label_visibility="collapsed",
        key="sidebar_nav",
    )

    st.markdown(
        """
        <div class="sidebar-card" style="margin-top: 0.65rem;">
            <h4>🧭 Ringkasan Fitur (5 Modul)</h4>
            <p><strong>1. Regresi Linear:</strong> Prediksi progresi diabetes (MSE & R²).</p>
            <p><strong>2. Klasifikasi:</strong> Random Forest Iris, Confusion Matrix & uji data baru.</p>
            <p><strong>3. Clustering:</strong> K-Means interaktif dengan visualisasi centroid.</p>
            <p><strong>4. Retraining:</strong> Simpan data Iris ke MongoDB & latih ulang otomatis.</p>
            <p><strong>5. Komentar Publik:</strong> Ulasan & rating pengguna real-time.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# HERO HEADER UTAMA
# ==========================================
st.markdown(
    """
    <div class="hero-banner">
        <div>
            <h1>🤖 Dashboard Machine Learning - TAS AI</h1>
            <p>Aplikasi web interaktif untuk Regresi, Klasifikasi, Clustering, Retraining Model, dan Integrasi MongoDB Atlas.</p>
        </div>
        <div class="hero-badges">
            <span class="hero-badge">⚡ Scikit-Learn</span>
            <span class="hero-badge">📊 Plotly Interactive</span>
            <span class="hero-badge">🍃 MongoDB Atlas</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# TAB 1: REGRESI LINEAR
# ==========================================
if selected_menu == menu_options[0]:
    st.header("📈 1. Regresi Linear (Dataset Diabetes SKLearn)")
    st.markdown(
        '<p class="section-subtitle">Modul ini melatih model Regresi Linear menggunakan dataset Diabetes bawaan dari Scikit-Learn.</p>',
        unsafe_allow_html=True,
    )

    diabetes = load_diabetes(as_frame=True)
    df_reg = diabetes.frame
    X_reg = df_reg.drop(columns=["target"])
    y_reg = df_reg["target"]

    col_left, col_right = st.columns([1, 1.35])
    with col_left:
        test_size_reg = st.slider("Pilih Rasio Data Uji (Test Size)", 0.1, 0.5, 0.2, key="reg_split")
        X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=test_size_reg, random_state=42)

        model_reg = LinearRegression()
        model_reg.fit(X_train_r, y_train_r)
        y_pred_r = model_reg.predict(X_test_r)

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Mean Squared Error (MSE)", f"{mean_squared_error(y_test_r, y_pred_r):.2f}")
        with m2:
            st.metric("R² Score", f"{r2_score(y_test_r, y_pred_r):.4f}")

        st.subheader("Preview Dataset")
        st.dataframe(df_reg.head(10), use_container_width=True, height=225)

    with col_right:
        df_reg_plot = pd.DataFrame({
            "Aktual": y_test_r.values,
            "Prediksi": y_pred_r,
            "Selisih": np.abs(y_test_r.values - y_pred_r),
        })

        fig1 = px.scatter(
            df_reg_plot,
            x="Aktual",
            y="Prediksi",
            color="Selisih",
            color_continuous_scale=["#0EA5E9", "#4F46E5", "#EC4899"],
            hover_data={"Aktual": ":.1f", "Prediksi": ":.1f", "Selisih": ":.2f"},
            labels={"Aktual": "Nilai Aktual Target", "Prediksi": "Nilai Prediksi Target", "Selisih": "Error Absolut"},
            title="Visualisasi Nilai Aktual vs Prediksi (Interaktif)",
            template="plotly_white",
        )
        min_val = float(min(y_test_r.min(), y_pred_r.min()))
        max_val = float(max(y_test_r.max(), y_pred_r.max()))
        fig1.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Garis Prediksi Ideal",
                line=dict(color="#F43F5E", width=2.5, dash="dash"),
            )
        )
        fig1.update_traces(marker=dict(size=8, opacity=0.82, line=dict(width=1, color="#FFFFFF")), selector=dict(mode="markers"))
        fig1.update_layout(
            height=410,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=15, r=15, t=55, b=15),
        )
        st.plotly_chart(fig1, use_container_width=True)

# ==========================================
# TAB 2: KLASIFIKASI
# ==========================================
elif selected_menu == menu_options[1]:
    st.header("🌺 2. Klasifikasi Bunga Iris (Random Forest)")
    st.markdown(
        '<p class="section-subtitle">Modul ini memprediksi spesies bunga Iris menggunakan algoritma Random Forest Classifier.</p>',
        unsafe_allow_html=True,
    )

    iris = load_iris(as_frame=True)
    df_cls = iris.frame
    X_cls = iris.data
    y_cls = iris.target

    col_left, col_cm, col_form = st.columns([1, 1.05, 0.95])
    with col_left:
        n_trees = st.slider("Jumlah Pohon (n_estimators)", 10, 100, 50, step=10, key="cls_trees")
        test_size_cls = st.slider("Rasio Data Uji (Test Size)", 0.1, 0.5, 0.2, key="cls_split")

        X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cls, y_cls, test_size=test_size_cls, random_state=42)
        model_cls = RandomForestClassifier(n_estimators=n_trees, random_state=42)
        model_cls.fit(X_train_c, y_train_c)
        y_pred_c = model_cls.predict(X_test_c)
        acc = accuracy_score(y_test_c, y_pred_c)

        st.metric("Tingkat Akurasi Model", f"{acc * 100:.2f}%")
        st.subheader("Preview Dataset Iris")
        st.dataframe(df_cls.head(10), use_container_width=True, height=175)

    with col_cm:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test_c, y_pred_c)
        target_labels = [name.capitalize() for name in iris.target_names]
        fig2 = px.imshow(
            cm,
            text_auto=True,
            x=target_labels,
            y=target_labels,
            color_continuous_scale=[[0, "#EEF2FF"], [0.5, "#6366F1"], [1, "#312E81"]],
            labels=dict(x="Prediksi Model", y="Kelas Aktual", color="Jumlah"),
            aspect="auto",
            template="plotly_white",
        )
        fig2.update_traces(textfont=dict(size=15, family="sans-serif"))
        fig2.update_layout(
            height=360,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col_form:
        st.subheader("Uji Prediksi Data Baru")
        with st.container(border=True):
            c_in1, c_in2 = st.columns(2)
            with c_in1:
                sl = st.number_input("Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.1)
                pl = st.number_input("Petal Length (cm)", min_value=1.0, max_value=7.0, value=1.4)
            with c_in2:
                sw = st.number_input("Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.5)
                pw = st.number_input("Petal Width (cm)", min_value=0.1, max_value=2.5, value=0.2)

            if st.button("Prediksi Spesies", use_container_width=True):
                input_data = pd.DataFrame([[sl, sw, pl, pw]], columns=iris.feature_names)
                res = model_cls.predict(input_data)[0]
                st.success(f"Hasil Prediksi Spesies: **{iris.target_names[res].upper()}**")

# ==========================================
# TAB 3: CLUSTERING
# ==========================================
elif selected_menu == menu_options[2]:
    st.header("🎯 3. Clustering Data (K-Means)")
    st.markdown(
        '<p class="section-subtitle">Modul ini mengelompokkan titik data secara otomatis tanpa label menggunakan algoritma K-Means.</p>',
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1, 1.35])
    with col_left:
        n_clusters = st.slider("Pilih Jumlah Cluster (k)", min_value=2, max_value=6, value=3, key="k_val")
        n_samples = st.slider("Jumlah Sampel Data", min_value=100, max_value=500, value=300, step=50, key="sample_val")

        X_cluster, _ = make_blobs(n_samples=n_samples, centers=4, cluster_std=0.8, random_state=42)
        df_cluster = pd.DataFrame(X_cluster, columns=["Fitur_X", "Fitur_Y"])

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_cluster)
        centroids = kmeans.cluster_centers_

        st.metric("Nilai Inertia (SSE)", f"{kmeans.inertia_:.2f}")
        st.subheader("Preview Data Sintetis")
        st.dataframe(df_cluster.head(10), use_container_width=True, height=180)

    with col_right:
        df_cluster_plot = df_cluster.copy()
        df_cluster_plot["Cluster"] = [f"Cluster {lbl + 1}" for lbl in labels]

        palette = ["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6"]
        fig3 = px.scatter(
            df_cluster_plot,
            x="Fitur_X",
            y="Fitur_Y",
            color="Cluster",
            color_discrete_sequence=palette,
            title=f"Visualisasi Cluster & Centroid K-Means (k = {n_clusters})",
            labels={"Fitur_X": "Fitur X", "Fitur_Y": "Fitur Y"},
            template="plotly_white",
        )
        fig3.update_traces(marker=dict(size=8, opacity=0.82, line=dict(width=0.8, color="#FFFFFF")))
        fig3.add_trace(
            go.Scatter(
                x=centroids[:, 0],
                y=centroids[:, 1],
                mode="markers",
                name="Centroid (Pusat Cluster)",
                marker=dict(
                    symbol="x",
                    size=15,
                    color="#EF4444",
                    line=dict(width=2, color="#0F172A"),
                ),
                hovertemplate="Centroid<br>Fitur X: %{x:.2f}<br>Fitur Y: %{y:.2f}<extra></extra>",
            )
        )
        fig3.update_layout(
            height=410,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=15, r=15, t=55, b=15),
        )
        st.plotly_chart(fig3, use_container_width=True)

# ==========================================
# TAB 4: TAMBAH DATA & RETRAINING (MONGODB)
# ==========================================
elif selected_menu == menu_options[3]:
    st.header("📥 4. Tambah Data & Retrain Model (MongoDB Integration)")
    st.markdown(
        '<p class="section-subtitle">Masukkan sampel data Bunga Iris baru untuk disimpan ke MongoDB Atlas dan melatih ulang model secara otomatis.</p>',
        unsafe_allow_html=True,
    )

    top_metrics = st.container()
    col_form, col_table = st.columns([1, 1.15])

    # 1. Form Input Data Baru
    with col_form:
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

            btn_submit = st.form_submit_button("Simpan ke MongoDB & Retrain Model", use_container_width=True)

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
                "target": int(target_species),
            }
            collection.insert_one(new_doc)
            with col_form:
                st.success("✅ Data baru berhasil disimpan ke MongoDB Atlas!")

        # 3. Ambil Data Bawaan + Data Tambahan dari MongoDB
        iris_data = load_iris()
        df_base = pd.DataFrame(iris_data.data, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
        df_base["target"] = iris_data.target

        # Load data tambahan dari database MongoDB
        custom_data = list(collection.find({}, {"_id": 0}))
        if custom_data:
            df_custom = pd.DataFrame(custom_data)
            df_full = pd.concat([df_base, df_custom], ignore_index=True)
        else:
            df_full = df_base.copy()

        # 4. Process Retraining Model
        X_retrain = df_full[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
        y_retrain = df_full["target"]

        X_train_rt, X_test_rt, y_train_rt, y_test_rt = train_test_split(X_retrain, y_retrain, test_size=0.2, random_state=42)
        model_retrain = RandomForestClassifier(n_estimators=50, random_state=42)
        model_retrain.fit(X_train_rt, y_train_rt)

        acc_retrain = accuracy_score(y_test_rt, model_retrain.predict(X_test_rt))

        # 5. Ringkasan Status Dataset (4 Kolom Sejajar)
        with top_metrics:
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                st.metric(label="Data Original", value="150")
            with m_col2:
                st.metric(label="Data MongoDB", value=f"{len(custom_data)}")
            with m_col3:
                st.metric(label="Total Dataset", value=f"{len(df_full)}")
            with m_col4:
                st.metric(label="Akurasi Retrain", value=f"{acc_retrain * 100:.2f}%")

        with col_table:
            st.subheader("📋 Sampel Data Tambahan dari MongoDB")
            if custom_data:
                st.dataframe(pd.DataFrame(custom_data).tail(8), use_container_width=True, height=270)
            else:
                st.info("Belum ada data tambahan di collection `iris_custom`. Tambahkan sampel baru melalui form di sebelah kiri.")

    else:
        st.error("❌ Gagal terhubung ke MongoDB Atlas. Pastikan koneksi internet stabil.")

# ==========================================
# TAB 5: KOMENTAR PUBLIK (MONGODB INTEGRATION)
# ==========================================
elif selected_menu == menu_options[4]:
    st.header("💬 5. Komentar & Ulasan Publik")
    st.markdown(
        '<p class="section-subtitle">Berikan masukan, saran, atau komentar Anda mengenai Dashboard Machine Learning ini. Data akan tersimpan di MongoDB Atlas.</p>',
        unsafe_allow_html=True,
    )

    client = get_mongo_client()

    if client:
        db = client["tas_ai_db"]
        comments_col = db["komentar"]

        top_metrics = st.container()
        col_form, col_list = st.columns([1, 1.15])

        # Form Input Komentar Baru
        with col_form:
            with st.form("form_komentar"):
                st.subheader("Tulis Ulasan Anda")
                col_k1, col_k2 = st.columns(2)

                with col_k1:
                    nama_pengirim = st.text_input("Nama Lengkap", placeholder="Masukkan nama Anda...")
                with col_k2:
                    email_pengirim = st.text_input("Email (Opsional)", placeholder="contoh@email.com")

                rating = st.select_slider("Rating Kepuasan Dashboard", options=["⭐", "⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐"], value="⭐⭐⭐⭐⭐")
                pesan_komentar = st.text_area("Pesan Komentar / Masukan", placeholder="Tuliskan ulasan atau saran Anda di sini...", height=75)

                btn_kirim = st.form_submit_button("Kirim Ulasan", use_container_width=True)

            if btn_kirim:
                if nama_pengirim.strip() == "" or pesan_komentar.strip() == "":
                    st.warning("⚠️ Mohon lengkapi Nama dan Pesan Komentar sebelum mengirim!")
                else:
                    doc_comment = {
                        "nama": nama_pengirim,
                        "email": email_pengirim,
                        "rating": rating,
                        "pesan": pesan_komentar,
                        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    comments_col.insert_one(doc_comment)
                    st.success("🎉 Terima kasih! Ulasan Anda telah berhasil tersimpan.")

        # Tampilkan Daftar Komentar Publik
        list_komentar = list(comments_col.find({}, {"_id": 0}).sort("waktu", -1))

        with top_metrics:
            if list_komentar:
                ratings_num = [max(1, str(item.get("rating", "")).count("⭐")) for item in list_komentar]
                avg_rating = sum(ratings_num) / len(ratings_num)
                five_star_count = sum(1 for r in ratings_num if r == 5)
            else:
                avg_rating = 0.0
                five_star_count = 0

            c_met1, c_met2, c_met3 = st.columns(3)
            with c_met1:
                st.metric("Total Ulasan Masuk", f"{len(list_komentar)}")
            with c_met2:
                st.metric("Rata-Rata Rating", f"{avg_rating:.1f} / 5.0 ⭐")
            with c_met3:
                st.metric("Ulasan Bintang 5", f"{five_star_count}")

        with col_list:
            st.subheader("📋 Ulasan Pengguna Terbaru")
            if list_komentar:
                with st.container(height=320, border=False):
                    for item in list_komentar:
                        safe_name = html.escape(str(item.get("nama", "Anonim")))
                        safe_rating = html.escape(str(item.get("rating", "")))
                        safe_time = html.escape(str(item.get("waktu", "")))
                        safe_msg = html.escape(str(item.get("pesan", ""))).replace("\n", "<br>")

                        st.markdown(
                            f"""
                            <div class="comment-card">
                                <div class="comment-header">
                                    <div>
                                        <span class="comment-author">👤 {safe_name}</span>
                                        <span class="comment-meta"> • 🕒 {safe_time}</span>
                                    </div>
                                    <span class="comment-rating">{safe_rating}</span>
                                </div>
                                <p class="comment-body">{safe_msg}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            else:
                st.info("Belum ada ulasan publik. Jadilah yang pertama memberikan komentar!")

    else:
        st.error("❌ Gagal terhubung ke MongoDB Atlas.")
