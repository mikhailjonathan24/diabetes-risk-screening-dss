import html
import os
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pymongo import MongoClient
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- BYPASS DNS KHUSUS STREAMLIT ---
import dns.resolver
dns.resolver.default_resolver = dns.resolver.Resolver(configure=False)
dns.resolver.default_resolver.nameservers = ["8.8.8.8", "1.1.1.1"]
dns.resolver.default_resolver.timeout = 2.0
dns.resolver.default_resolver.lifetime = 3.0
# ---------------------------------------------------------------------

CLINICAL_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
DB_NAME = "tas_ai_db"


def get_mongo_uri():
    """Membaca MONGO_URI dari st.secrets atau environment variable secara aman."""
    try:
        uri = st.secrets.get("MONGO_URI", os.getenv("MONGO_URI", ""))
    except Exception:
        uri = os.getenv("MONGO_URI", "")
    return str(uri).strip()


@st.cache_resource
def get_mongo_client():
    mongo_uri = get_mongo_uri()
    if not mongo_uri:
        return None
    try:
        client = MongoClient(
            mongo_uri,
            serverSelectionTimeoutMS=4000,
            connectTimeoutMS=4000,
        )
        client.admin.command("ping")
        return client
    except Exception:
        return None


@st.cache_data
def load_diabetes_data():
    """Memuat diabetes.csv dan menyiapkan salinan bersih df_clean (0 klinis -> NaN)."""
    df_raw = pd.read_csv("diabetes.csv")
    df_clean = df_raw.copy()
    df_clean[CLINICAL_ZERO_COLS] = df_clean[CLINICAL_ZERO_COLS].replace(0, np.nan)
    return df_raw, df_clean


def build_model_pipelines():
    """Mendefinisikan 3 Pipeline ML anti-data leakage konsisten dengan notebook."""
    return {
        "Logistic Regression (Baseline)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
        "Random Forest (Model Utama)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
            )),
        ]),
    }


@st.cache_resource
def train_all_models():
    """Melatih ketiga pipeline pada stratified split dan menghitung seluruh metrik evaluasi."""
    _, df_clean = load_diabetes_data()
    X = df_clean.drop(columns=["Outcome"])
    y = df_clean["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipelines = build_model_pipelines()
    fitted_models = {}
    eval_rows = []
    eval_details = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        fitted_models[name] = pipe
        eval_details[name] = {
            "cm": cm,
            "fpr": fpr,
            "tpr": tpr,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }
        eval_rows.append({
            "Model": name,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1-Score": round(float(f1_score(y_test, y_pred)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_test, y_proba)), 4),
        })

    rf_clf = fitted_models["Random Forest (Model Utama)"].named_steps["clf"]
    feature_importance_df = pd.DataFrame({
        "Fitur": list(X.columns),
        "Importance": rf_clf.feature_importances_,
    }).sort_values(by="Importance", ascending=True)

    return {
        "fitted_models": fitted_models,
        "df_eval": pd.DataFrame(eval_rows),
        "eval_details": eval_details,
        "feature_importance_df": feature_importance_df,
        "feature_names": list(X.columns),
    }


def triage_decision(prob):
    """Mengonversi probabilitas diabetes menjadi level triase, warna, dan rekomendasi klinis."""
    if prob < 0.35:
        return {
            "level": "Risiko Rendah",
            "badge": "🟢",
            "color": "#16A34A",
            "bg": "#DCFCE7",
            "border": "#86EFAC",
            "rekomendasi": (
                "Pertahankan pola hidup sehat, olahraga rutin, dan cek kesehatan berkala tiap 1 tahun."
            ),
        }
    if prob < 0.65:
        return {
            "level": "Risiko Sedang (Waspada)",
            "badge": "🟡",
            "color": "#D97706",
            "bg": "#FEF3C7",
            "border": "#FCD34D",
            "rekomendasi": (
                "Modifikasi pola makan rendah gula, aktivitas fisik terukur, dan jadwalkan tes ulang "
                "glukosa puasa dalam 1–3 bulan."
            ),
        }
    return {
        "level": "Risiko Tinggi (Prioritas)",
        "badge": "🔴",
        "color": "#DC2626",
        "bg": "#FEE2E2",
        "border": "#FCA5A5",
        "rekomendasi": (
            "Segera konsultasi ke dokter dan lakukan pemeriksaan konfirmasi laboratorium "
            "(HbA1c atau TTGO)."
        ),
    }


# Konfigurasi Halaman
st.set_page_config(
    page_title="DSS Skrining Risiko Diabetes - TAS AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CUSTOM CSS MODERN, BERWARNA & RESPONSIVE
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
            padding-top: 1.85rem;
            padding-bottom: 0.5rem;
            padding-left: 1.75rem;
            padding-right: 1.75rem;
            max-width: 100%;
        }

        /* Hero Header Banner (Compact) */
        .hero-banner {
            background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #0EA5E9 100%);
            padding: 0.9rem 1.45rem;
            border-radius: 14px;
            color: #FFFFFF;
            box-shadow: 0 8px 20px -5px rgba(79, 70, 229, 0.30);
            margin-bottom: 0.7rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.6rem;
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.38rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0.2rem 0 0 0;
            font-size: 0.84rem;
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
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            color: #FFFFFF;
        }

        /* Heading lebih rapat */
        h2 {
            font-size: 1.24rem !important;
            margin-top: 0.05rem !important;
            margin-bottom: 0.18rem !important;
            padding-top: 0 !important;
        }
        h3 {
            font-size: 0.98rem !important;
            margin-top: 0.2rem !important;
            margin-bottom: 0.3rem !important;
        }

        /* Metric Card Styling */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #4F46E5;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
        }
        [data-testid="stMetricLabel"] {
            font-weight: 600;
            color: #475569;
            font-size: 0.78rem;
        }
        [data-testid="stMetricValue"] {
            font-weight: 700;
            color: #1E1B4B;
            font-size: 1.28rem;
        }

        /* Sidebar Navigation Radio Styling */
        [data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.32rem;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: #FFFFFF;
            border: 1px solid #E0E7FF;
            border-radius: 10px;
            padding: 0.42rem 0.72rem;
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
            padding: 0.8rem 1rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        }

        /* Buttons */
        div.stButton > button,
        div.stFormSubmitButton > button {
            background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            padding: 0.42rem 0.95rem;
            font-weight: 600;
            box-shadow: 0 4px 10px rgba(79, 70, 229, 0.22);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button:hover,
        div.stFormSubmitButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(79, 70, 229, 0.34);
            color: #FFFFFF;
        }

        /* Section Subtitle */
        .section-subtitle {
            color: #475569;
            font-size: 0.85rem;
            margin-top: -0.1rem;
            margin-bottom: 0.55rem;
        }

        /* Sidebar Cards & Badges */
        .sidebar-card {
            background: #FFFFFF;
            border: 1px solid #E0E7FF;
            border-radius: 12px;
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.6rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .sidebar-card h4 {
            margin: 0 0 0.32rem 0;
            color: #312E81;
            font-size: 0.88rem;
            font-weight: 700;
        }
        .sidebar-card p {
            margin: 0.14rem 0;
            font-size: 0.78rem;
            color: #334155;
            line-height: 1.32;
        }
        .status-badge-ok {
            display: inline-block;
            background-color: #DCFCE7;
            color: #166534;
            border: 1px solid #86EFAC;
            border-radius: 999px;
            padding: 0.24rem 0.7rem;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .status-badge-offline {
            display: inline-block;
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FCD34D;
            border-radius: 999px;
            padding: 0.24rem 0.7rem;
            font-size: 0.76rem;
            font-weight: 700;
        }

        /* Triage Result Card (Modul 3) */
        .triage-card {
            border-radius: 12px;
            padding: 0.8rem 1rem;
            margin-bottom: 0.55rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
        }
        .triage-level {
            font-size: 1.05rem;
            font-weight: 800;
            margin: 0 0 0.25rem 0;
        }
        .triage-rec {
            font-size: 0.83rem;
            margin: 0;
            line-height: 1.4;
            color: #1E293B;
        }
        .disclaimer-box {
            background-color: #F1F5F9;
            border-left: 4px solid #64748B;
            border-radius: 8px;
            padding: 0.5rem 0.75rem;
            font-size: 0.76rem;
            color: #334155;
            margin-top: 0.45rem;
            margin-bottom: 0.45rem;
        }

        /* Comment Card (Modul 5) */
        .comment-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0EA5E9;
            border-radius: 10px;
            padding: 0.58rem 0.85rem;
            margin-bottom: 0.5rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .comment-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-bottom: 0.22rem;
        }
        .comment-author {
            font-weight: 700;
            color: #0F172A;
            font-size: 0.84rem;
        }
        .comment-meta {
            font-size: 0.72rem;
            color: #64748B;
        }
        .comment-rating {
            background: #EEF2FF;
            color: #4338CA;
            border-radius: 999px;
            padding: 0.1rem 0.5rem;
            font-size: 0.72rem;
            font-weight: 600;
        }
        .comment-body {
            color: #334155;
            font-size: 0.8rem;
            line-height: 1.35;
            margin: 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# DATA, MODEL & KONEKSI
# ==========================================
df_raw, df_clean = load_diabetes_data()
model_bundle = train_all_models()
mongo_client = get_mongo_client()

menu_options = [
    "1. Eksplorasi Data Klinis",
    "2. Komparasi Model AI",
    "3. Simulasi Skrining & Triase",
    "4. Tambah Data & Retraining",
    "5. Riwayat Skrining & Ulasan",
]

# ==========================================
# SIDEBAR INFORMATIF & NAVIGASI KIRI
# ==========================================
with st.sidebar:
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #4F46E5, #0EA5E9); padding: 0.75rem 0.95rem; border-radius: 12px; color: white; margin-bottom: 0.65rem;">
            <div style="font-size: 1.02rem; font-weight: 800;">🩺 Dashboard ML - TAS AI</div>
            <div style="font-size: 0.75rem; opacity: 0.92;">DSS Skrining Risiko Diabetes & MongoDB Atlas</div>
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
        st.markdown('<span class="status-badge-offline">🟡 Mode Offline (MongoDB belum terhubung)</span>', unsafe_allow_html=True)

    st.markdown('<div style="margin-top: 0.65rem;"><strong>🧭 Navigasi Modul</strong></div>', unsafe_allow_html=True)
    selected_menu = st.radio(
        "Pilih Modul",
        menu_options,
        label_visibility="collapsed",
        key="sidebar_nav",
    )

    st.markdown(
        """
        <div class="sidebar-card" style="margin-top: 0.55rem;">
            <h4>📋 Ringkasan Fitur (5 Modul)</h4>
            <p><strong>1. Eksplorasi Data:</strong> Audit hidden missing values & korelasi klinis.</p>
            <p><strong>2. Komparasi Model:</strong> Evaluasi LogReg, Random Forest & Gradient Boosting.</p>
            <p><strong>3. Skrining & Triase:</strong> Simulasi probabilitas risiko, rekomendasi & log DB.</p>
            <p><strong>4. Retraining:</strong> Tambah sampel diabetes ke MongoDB & latih ulang RF.</p>
            <p><strong>5. Riwayat & Ulasan:</strong> Log skrining pasien & ulasan pengguna.</p>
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
            <h1>🩺 Sistem Pendukung Keputusan Skrining Risiko Diabetes</h1>
            <p>Intelligent Decision Support System berbasis dataset klinis Pima Indians Diabetes (<code>diabetes.csv</code>) & MongoDB Atlas.</p>
        </div>
        <div class="hero-badges">
            <span class="hero-badge">⚡ Anti-Data Leakage Pipeline</span>
            <span class="hero-badge">📊 Plotly Interactive</span>
            <span class="hero-badge">🍃 MongoDB Atlas</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# MODUL 1: EKSPLORASI DATA KLINIS
# ==========================================
if selected_menu == menu_options[0]:
    st.header("1. Eksplorasi Data Klinis (Dataset Diabetes)")
    st.markdown(
        '<p class="section-subtitle">Audit kualitas data Pima Indians Diabetes: deteksi nilai 0 mustahil secara medis (hidden missing values) dan korelasi fitur setelah pembersihan.</p>',
        unsafe_allow_html=True,
    )

    total_obs = len(df_raw)
    diabetes_pct = float(df_raw["Outcome"].mean() * 100)
    insulin_zero_pct = float((df_raw["Insulin"] == 0).mean() * 100)
    dup_count = int(df_raw.duplicated().sum())

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Observasi", f"{total_obs}")
    with m2:
        st.metric("Kasus Diabetes (Outcome=1)", f"{diabetes_pct:.1f}%")
    with m3:
        st.metric("Hidden Missing Insulin", f"{insulin_zero_pct:.1f}%")
    with m4:
        st.metric("Baris Duplikat", f"{dup_count}")

    col_left, col_right = st.columns([1, 1.15])
    with col_left:
        hidden_df = pd.DataFrame({
            "Fitur Klinis": CLINICAL_ZERO_COLS,
            "Jumlah_0": [int((df_raw[col] == 0).sum()) for col in CLINICAL_ZERO_COLS],
            "Persentase": [round(float((df_raw[col] == 0).mean() * 100), 2) for col in CLINICAL_ZERO_COLS],
        }).sort_values(by="Persentase", ascending=True)

        fig_hm = px.bar(
            hidden_df,
            x="Persentase",
            y="Fitur Klinis",
            orientation="h",
            text="Persentase",
            color="Persentase",
            color_continuous_scale=["#38BDF8", "#6366F1", "#EC4899"],
            hover_data={"Jumlah_0": True, "Persentase": ":.2f"},
            title="Persentase Hidden Missing Values (Nilai 0 Klinis)",
            labels={"Persentase": "Persentase Nilai 0 (%)", "Fitur Klinis": "Fitur"},
            template="plotly_white",
        )
        fig_hm.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_hm.update_layout(
            height=330,
            coloraxis_showscale=False,
            xaxis=dict(range=[0, 62]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=10, r=20, t=42, b=10),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_right:
        corr_mat = df_clean.corr().round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-0.5,
            zmax=1.0,
            aspect="auto",
            title="Heatmap Korelasi Klinis (Setelah Konversi 0 → NaN)",
            template="plotly_white",
        )
        fig_corr.update_traces(textfont=dict(size=10))
        fig_corr.update_layout(
            height=330,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=10, r=10, t=42, b=10),
        )
        st.plotly_chart(fig_corr, use_container_width=True)

# ==========================================
# MODUL 2: KOMPARASI MODEL AI
# ==========================================
elif selected_menu == menu_options[1]:
    st.header("2. Komparasi Model AI (Pipeline Anti-Data Leakage)")
    st.markdown(
        '<p class="section-subtitle">Perbandingan Logistic Regression, Random Forest, dan Gradient Boosting dengan SimpleImputer(median) di dalam Pipeline pada Stratified Split 80:20.</p>',
        unsafe_allow_html=True,
    )

    df_eval = model_bundle["df_eval"]
    eval_details = model_bundle["eval_details"]
    df_fi = model_bundle["feature_importance_df"]

    col_left, col_right = st.columns([1.1, 1])
    with col_left:
        st.dataframe(df_eval, use_container_width=True, height=142, hide_index=True)

        metrics_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        df_melt = df_eval.melt(
            id_vars="Model",
            value_vars=metrics_cols,
            var_name="Metrik",
            value_name="Skor",
        )
        fig_bar = px.bar(
            df_melt,
            x="Metrik",
            y="Skor",
            color="Model",
            barmode="group",
            color_discrete_sequence=["#0EA5E9", "#4F46E5", "#10B981"],
            title="Perbandingan Metrik Evaluasi 3 Model",
            template="plotly_white",
        )
        fig_bar.update_layout(
            height=295,
            yaxis=dict(range=[0, 1.05]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
            margin=dict(l=10, r=10, t=55, b=10),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        chosen_model = st.selectbox(
            "Pilih Model untuk Confusion Matrix",
            options=list(eval_details.keys()),
            index=1,
            key="cm_model_select",
        )
        cm = eval_details[chosen_model]["cm"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Tidak (0)", "Diabetes (1)"],
            y=["Tidak (0)", "Diabetes (1)"],
            color_continuous_scale=[[0, "#EEF2FF"], [0.5, "#6366F1"], [1, "#312E81"]],
            labels=dict(x="Prediksi Model", y="Kelas Aktual", color="Jumlah"),
            aspect="auto",
            title=f"Confusion Matrix — {chosen_model}",
            template="plotly_white",
        )
        fig_cm.update_traces(textfont=dict(size=14))
        fig_cm.update_layout(
            height=180,
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=10, r=10, t=36, b=8),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        fig_fi = px.bar(
            df_fi,
            x="Importance",
            y="Fitur",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#93C5FD", "#6366F1", "#312E81"],
            title="Feature Importance — Random Forest (Model Utama)",
            template="plotly_white",
        )
        fig_fi.update_traces(texttemplate="%{x:.3f}", textposition="outside")
        fig_fi.update_layout(
            height=195,
            coloraxis_showscale=False,
            xaxis=dict(range=[0, float(df_fi["Importance"].max()) * 1.22]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=10, r=20, t=36, b=8),
        )
        st.plotly_chart(fig_fi, use_container_width=True)

# ==========================================
# MODUL 3: SIMULASI SKRINING & TRIASE
# ==========================================
elif selected_menu == menu_options[2]:
    st.header("3. Simulasi Skrining & Triase Risiko Diabetes")
    st.markdown(
        '<p class="section-subtitle">Masukkan profil klinis pasien atau gunakan tombol preset skenario untuk memprediksi probabilitas risiko dan rekomendasi triase.</p>',
        unsafe_allow_html=True,
    )

    PRESETS = {
        "low": {
            "in_code": "PAS-LOW-01",
            "in_preg": 1, "in_glu": 92.0, "in_bp": 68.0, "in_skin": 22.0,
            "in_ins": 85.0, "in_bmi": 23.5, "in_dpf": 0.21, "in_age": 24,
        },
        "med": {
            "in_code": "PAS-MED-02",
            "in_preg": 2, "in_glu": 122.0, "in_bp": 74.0, "in_skin": 28.0,
            "in_ins": 125.0, "in_bmi": 30.5, "in_dpf": 0.38, "in_age": 32,
        },
        "high": {
            "in_code": "PAS-HIGH-03",
            "in_preg": 6, "in_glu": 178.0, "in_bp": 88.0, "in_skin": 38.0,
            "in_ins": 240.0, "in_bmi": 38.4, "in_dpf": 0.85, "in_age": 49,
        },
    }

    for k, v in PRESETS["med"].items():
        if k not in st.session_state:
            st.session_state[k] = v

    def apply_preset(preset_key):
        for field_key, field_val in PRESETS[preset_key].items():
            st.session_state[field_key] = field_val

    col_left, col_right = st.columns([1.05, 1.1])
    with col_left:
        b1, b2, b3 = st.columns(3)
        with b1:
            st.button("🟢 Skenario 1: Rendah", on_click=apply_preset, args=("low",), use_container_width=True)
        with b2:
            st.button("🟡 Skenario 2: Sedang", on_click=apply_preset, args=("med",), use_container_width=True)
        with b3:
            st.button("🔴 Skenario 3: Tinggi", on_click=apply_preset, args=("high",), use_container_width=True)

        with st.container(border=True):
            patient_code = st.text_input("Kode / Inisial Pasien (Opsional, jaga privasi)", key="in_code")
            c_in1, c_in2 = st.columns(2)
            with c_in1:
                preg = st.number_input("Pregnancies", min_value=0, max_value=20, step=1, key="in_preg")
                glu = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=300.0, step=1.0, key="in_glu")
                bp = st.number_input("BloodPressure (mmHg)", min_value=0.0, max_value=200.0, step=1.0, key="in_bp")
                skin = st.number_input("SkinThickness (mm)", min_value=0.0, max_value=120.0, step=1.0, key="in_skin")
            with c_in2:
                ins = st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=900.0, step=1.0, key="in_ins")
                bmi = st.number_input("BMI (kg/m²)", min_value=0.0, max_value=80.0, step=0.1, key="in_bmi")
                dpf = st.number_input("DiabetesPedigreeFunction", min_value=0.0, max_value=3.0, step=0.01, key="in_dpf")
                age = st.number_input("Age (tahun)", min_value=1, max_value=120, step=1, key="in_age")

            analyze_clicked = st.button("Analisis Risiko & Triase", use_container_width=True)

        if analyze_clicked:
            raw_input = {
                "Pregnancies": int(preg),
                "Glucose": float(glu),
                "BloodPressure": float(bp),
                "SkinThickness": float(skin),
                "Insulin": float(ins),
                "BMI": float(bmi),
                "DiabetesPedigreeFunction": float(dpf),
                "Age": int(age),
            }
            df_in = pd.DataFrame([raw_input], columns=model_bundle["feature_names"])
            df_in[CLINICAL_ZERO_COLS] = df_in[CLINICAL_ZERO_COLS].replace(0, np.nan)

            model_probs = {
                m_name: float(m_pipe.predict_proba(df_in)[:, 1][0])
                for m_name, m_pipe in model_bundle["fitted_models"].items()
            }
            main_prob = model_probs["Random Forest (Model Utama)"]
            triage_info = triage_decision(main_prob)

            st.session_state["last_screening"] = {
                "kode_pasien": patient_code.strip() if patient_code.strip() else "ANONIM",
                "input": raw_input,
                "model_probs": model_probs,
                "main_prob": main_prob,
                "triage": triage_info,
            }

    with col_right:
        screening = st.session_state.get("last_screening")
        if screening:
            main_prob = screening["main_prob"]
            triage = screening["triage"]

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(main_prob * 100, 2),
                    number={"suffix": "%", "font": {"size": 30, "color": "#0F172A"}},
                    title={"text": "Probabilitas Risiko Diabetes (Random Forest)", "font": {"size": 13}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": triage["color"]},
                        "steps": [
                            {"range": [0, 35], "color": "#DCFCE7"},
                            {"range": [35, 65], "color": "#FEF3C7"},
                            {"range": [65, 100], "color": "#FEE2E2"},
                        ],
                        "threshold": {
                            "line": {"color": "#0F172A", "width": 3},
                            "thickness": 0.75,
                            "value": round(main_prob * 100, 2),
                        },
                    },
                )
            )
            fig_gauge.update_layout(
                height=195,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=35, b=5),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            st.markdown(
                f"""
                <div class="triage-card" style="background:{triage['bg']}; border:1px solid {triage['border']}; border-left:5px solid {triage['color']};">
                    <div class="triage-level" style="color:{triage['color']};">{triage['badge']} {html.escape(triage['level'])}</div>
                    <p class="triage-rec"><strong>Rekomendasi:</strong> {html.escape(triage['rekomendasi'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p_cols = st.columns(3)
            short_names = [
                ("Logistic Reg.", "Logistic Regression (Baseline)"),
                ("Random Forest", "Random Forest (Model Utama)"),
                ("Grad. Boosting", "Gradient Boosting"),
            ]
            for col_p, (short_lbl, full_lbl) in zip(p_cols, short_names):
                with col_p:
                    st.metric(short_lbl, f"{screening['model_probs'][full_lbl] * 100:.1f}%")

            st.markdown(
                '<div class="disclaimer-box">⚠️ <strong>Disclaimer Medis:</strong> Hasil ini merupakan alat bantu skrining awal berbasis AI dan <strong>bukan diagnosis final dokter</strong>.</div>',
                unsafe_allow_html=True,
            )

            if st.button("💾 Simpan Hasil Skrining ke MongoDB", use_container_width=True):
                if mongo_client:
                    log_doc = {
                        "kode_pasien": screening["kode_pasien"],
                        **screening["input"],
                        "probabilitas_rf": round(main_prob, 4),
                        "probabilitas_logreg": round(screening["model_probs"]["Logistic Regression (Baseline)"], 4),
                        "probabilitas_gb": round(screening["model_probs"]["Gradient Boosting"], 4),
                        "level_triase": triage["level"],
                        "rekomendasi": triage["rekomendasi"],
                        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    mongo_client[DB_NAME]["diabetes_screening_logs"].insert_one(log_doc)
                    st.success(f"✅ Hasil skrining `{screening['kode_pasien']}` tersimpan ke MongoDB!")
                else:
                    st.warning("🟡 Mode Offline: MongoDB belum terhubung, hasil skrining tidak dapat disimpan ke cloud.")
        else:
            st.info(
                "👈 Pilih salah satu tombol **Preset Skenario** atau isi fitur klinis pasien di sebelah kiri, "
                "lalu klik **Analisis Risiko & Triase** untuk melihat probabilitas, grafik gauge, dan rekomendasi triase."
            )

# ==========================================
# MODUL 4: TAMBAH DATA & RETRAINING
# ==========================================
elif selected_menu == menu_options[3]:
    st.header("4. Tambah Data Klinis & Retraining Model")
    st.markdown(
        '<p class="section-subtitle">Tambahkan data pasien terverifikasi (Outcome 0/1) ke MongoDB collection diabetes_custom untuk melatih ulang Pipeline Random Forest.</p>',
        unsafe_allow_html=True,
    )

    top_metrics = st.container()
    col_form, col_table = st.columns([1.05, 1])

    with col_form:
        with st.form("form_tambah_diabetes"):
            st.subheader("Form Sampel Klinis Terverifikasi")
            c1, c2 = st.columns(2)
            with c1:
                rt_preg = st.number_input("Pregnancies", min_value=0, max_value=20, value=2, step=1)
                rt_glu = st.number_input("Glucose (mg/dL)", min_value=1.0, max_value=300.0, value=130.0, step=1.0)
                rt_bp = st.number_input("BloodPressure (mmHg)", min_value=1.0, max_value=200.0, value=76.0, step=1.0)
                rt_skin = st.number_input("SkinThickness (mm)", min_value=1.0, max_value=120.0, value=28.0, step=1.0)
            with c2:
                rt_ins = st.number_input("Insulin (mu U/ml)", min_value=1.0, max_value=900.0, value=140.0, step=1.0)
                rt_bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=80.0, value=31.2, step=0.1)
                rt_dpf = st.number_input("DiabetesPedigreeFunction", min_value=0.01, max_value=3.0, value=0.42, step=0.01)
                rt_age = st.number_input("Age (tahun)", min_value=1, max_value=120, value=35, step=1)

            rt_outcome = st.selectbox(
                "Outcome Terverifikasi",
                options=[0, 1],
                format_func=lambda x: "0 — Tidak Diabetes" if x == 0 else "1 — Diabetes",
            )
            btn_retrain = st.form_submit_button("Simpan ke MongoDB & Retrain Model", use_container_width=True)

    custom_data = []
    if mongo_client:
        col_custom = mongo_client[DB_NAME]["diabetes_custom"]
        if btn_retrain:
            new_doc = {
                "Pregnancies": int(rt_preg),
                "Glucose": float(rt_glu),
                "BloodPressure": float(rt_bp),
                "SkinThickness": float(rt_skin),
                "Insulin": float(rt_ins),
                "BMI": float(rt_bmi),
                "DiabetesPedigreeFunction": float(rt_dpf),
                "Age": int(rt_age),
                "Outcome": int(rt_outcome),
            }
            col_custom.insert_one(new_doc)
            with col_form:
                st.success("✅ Data klinis baru berhasil disimpan ke `diabetes_custom`!")

        custom_data = list(col_custom.find({}, {"_id": 0}))
    elif btn_retrain:
        with col_form:
            st.warning("🟡 Mode Offline: Data tidak tersimpan ke MongoDB karena koneksi belum tersedia.")

    if custom_data:
        df_custom = pd.DataFrame(custom_data)[df_raw.columns]
        df_full_raw = pd.concat([df_raw, df_custom], ignore_index=True)
    else:
        df_full_raw = df_raw.copy()

    df_full_clean = df_full_raw.copy()
    df_full_clean[CLINICAL_ZERO_COLS] = df_full_clean[CLINICAL_ZERO_COLS].replace(0, np.nan)

    X_rt = df_full_clean.drop(columns=["Outcome"])
    y_rt = df_full_clean["Outcome"]
    X_tr_rt, X_te_rt, y_tr_rt, y_te_rt = train_test_split(
        X_rt, y_rt, test_size=0.2, random_state=42, stratify=y_rt
    )
    rf_retrain = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    rf_retrain.fit(X_tr_rt, y_tr_rt)
    y_pred_rt = rf_retrain.predict(X_te_rt)
    recall_rt = recall_score(y_te_rt, y_pred_rt)
    acc_rt = accuracy_score(y_te_rt, y_pred_rt)

    with top_metrics:
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.metric("Data Original", f"{len(df_raw)}")
        with mc2:
            st.metric("Data MongoDB", f"{len(custom_data)}")
        with mc3:
            st.metric("Total Dataset", f"{len(df_full_raw)}")
        with mc4:
            st.metric("Recall / Akurasi Retrain", f"{recall_rt * 100:.2f}%", delta=f"Acc: {acc_rt * 100:.2f}%")

    with col_table:
        st.subheader("📋 Sampel Data Tambahan (`diabetes_custom`)")
        if custom_data:
            st.dataframe(pd.DataFrame(custom_data).tail(10), use_container_width=True, height=295, hide_index=True)
        elif mongo_client:
            st.info("Belum ada data tambahan di `diabetes_custom`. Tambahkan sampel terverifikasi lewat form di kiri.")
        else:
            st.warning("🟡 Mode Offline: Model tetap dapat dilatih ulang secara lokal dengan 768 data original `diabetes.csv`.")

# ==========================================
# MODUL 5: RIWAYAT SKRINING & ULASAN
# ==========================================
elif selected_menu == menu_options[4]:
    st.header("5. Riwayat Skrining Pasien & Ulasan Pengguna")
    st.markdown(
        '<p class="section-subtitle">Pantau log hasil skrining diabetes pasien dan berikan ulasan evaluasi terhadap Sistem Pendukung Keputusan.</p>',
        unsafe_allow_html=True,
    )

    col_history, col_reviews = st.columns([1.08, 1])

    with col_history:
        st.subheader("🩺 Riwayat Skrining Pasien Terbaru")
        if mongo_client:
            logs_col = mongo_client[DB_NAME]["diabetes_screening_logs"]
            list_logs = list(logs_col.find({}, {"_id": 0}).sort("waktu", -1).limit(30))
            if list_logs:
                df_logs = pd.DataFrame(list_logs)
                preferred_cols = [
                    c for c in ["waktu", "kode_pasien", "probabilitas_rf", "level_triase", "Glucose", "BMI", "Age"]
                    if c in df_logs.columns
                ]
                df_logs_view = df_logs[preferred_cols].copy()
                if "probabilitas_rf" in df_logs_view.columns:
                    df_logs_view["probabilitas_rf"] = (df_logs_view["probabilitas_rf"] * 100).round(1).astype(str) + "%"
                df_logs_view = df_logs_view.rename(columns={
                    "waktu": "Waktu",
                    "kode_pasien": "Kode Pasien",
                    "probabilitas_rf": "Risiko RF",
                    "level_triase": "Level Triase",
                })
                st.metric("Total Log Skrining Tersimpan", f"{logs_col.count_documents({})}")
                st.dataframe(df_logs_view, use_container_width=True, height=285, hide_index=True)
            else:
                st.info("Belum ada riwayat skrining tersimpan. Simpan hasil dari modul **3. Simulasi Skrining & Triase**.")
        else:
            st.warning("🟡 Mode Offline: Riwayat skrining MongoDB (`diabetes_screening_logs`) tidak tersedia saat offline.")

    with col_reviews:
        st.subheader("💬 Form & Ulasan Pengguna")
        if mongo_client:
            comments_col = mongo_client[DB_NAME]["komentar"]

            with st.form("form_komentar"):
                ck1, ck2 = st.columns(2)
                with ck1:
                    nama_pengirim = st.text_input("Nama Lengkap", placeholder="Masukkan nama Anda...")
                with ck2:
                    email_pengirim = st.text_input("Email (Opsional)", placeholder="contoh@email.com")

                rating = st.select_slider(
                    "Rating Kepuasan DSS",
                    options=["⭐", "⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐"],
                    value="⭐⭐⭐⭐⭐",
                )
                pesan_komentar = st.text_area(
                    "Pesan Komentar / Masukan",
                    placeholder="Tuliskan ulasan atau masukan Anda...",
                    height=55,
                )
                btn_kirim = st.form_submit_button("Kirim Ulasan", use_container_width=True)

            if btn_kirim:
                if nama_pengirim.strip() == "" or pesan_komentar.strip() == "":
                    st.warning("⚠️ Mohon lengkapi Nama dan Pesan Komentar sebelum mengirim!")
                else:
                    comments_col.insert_one({
                        "nama": nama_pengirim.strip(),
                        "email": email_pengirim.strip(),
                        "rating": rating,
                        "pesan": pesan_komentar.strip(),
                        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })
                    st.success("🎉 Terima kasih! Ulasan Anda berhasil tersimpan.")

            list_komentar = list(comments_col.find({}, {"_id": 0}).sort("waktu", -1))
            if list_komentar:
                ratings_num = [max(1, str(item.get("rating", "")).count("⭐")) for item in list_komentar]
                avg_rating = sum(ratings_num) / len(ratings_num)
                st.caption(f"Total Ulasan: **{len(list_komentar)}** | Rata-Rata Rating: **{avg_rating:.1f} / 5.0 ⭐**")
                with st.container(height=155, border=False):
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
                st.info("Belum ada ulasan publik. Jadilah yang pertama memberikan ulasan!")
        else:
            st.warning("🟡 Mode Offline: Fitur ulasan MongoDB (`komentar`) tidak tersedia saat offline.")
