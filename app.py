import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Clustering Aktivitas Belajar Mahasiswa",
    page_icon="🎓",
    layout="centered",
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kmeans_model.pkl")

REQUIRED_COLS = ["total_clicks", "active_days", "submission_rate", "attendance_weekly"]

CLUSTER_INFO = {
    0: {
        "short": "Dormant",
        "status": "error",
        "risiko": "Sangat Tinggi",
        "ciri": "Hampir tidak pernah membuka LMS dan hampir tidak mengumpulkan tugas.",
        "rekomendasi": (
            "Hubungi mahasiswa secara langsung (pesan/telepon), tanyakan kendalanya, "
            "dan bantu masuk kembali ke LMS secepat mungkin."
        ),
    },
    1: {
        "short": "Pasif",
        "status": "warning",
        "risiko": "Tinggi",
        "ciri": "Aktivitas rendah dan putus-putus, baru sedikit tugas yang dikumpulkan.",
        "rekomendasi": (
            "Beri pengingat tenggat, target mingguan kecil, serta kelompok belajar atau mentor. "
            "Fokus awal: membiasakan mengumpulkan tugas."
        ),
    },
    2: {
        "short": "Cukup Aktif",
        "status": "info",
        "risiko": "Sedang",
        "ciri": "Rajin mengumpulkan tugas, namun frekuensi akses LMS dan kehadiran mingguan belum penuh.",
        "rekomendasi": (
            "Dorong keterlibatan lebih dalam melalui materi tambahan, kuis latihan, "
            "forum diskusi, dan umpan balik nilai."
        ),
    },
    3: {
        "short": "Sangat Aktif",
        "status": "success",
        "risiko": "Rendah",
        "ciri": "Hadir hampir setiap minggu, intensif mengakses LMS, dan hampir semua tugas selesai.",
        "rekomendasi": (
            "Berikan materi tantangan dan libatkan sebagai mentor sebaya untuk membantu "
            "mahasiswa di kelompok Pasif."
        ),
    },
}

PRESETS = {
    "Dormant": {"total_clicks": 5, "active_days": 1, "submission_rate": 0.00, "attendance_weekly": 0.03},
    "Pasif": {"total_clicks": 300, "active_days": 18, "submission_rate": 0.20, "attendance_weekly": 0.23},
    "Cukup Aktif": {"total_clicks": 950, "active_days": 52, "submission_rate": 0.89, "attendance_weekly": 0.64},
    "Sangat Aktif": {"total_clicks": 3200, "active_days": 135, "submission_rate": 0.97, "attendance_weekly": 0.95},
}


@st.cache_resource
def _load_artifact_cached(mtime: float):
    return joblib.load(MODEL_PATH)


def load_artifact():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"File model `{os.path.basename(MODEL_PATH)}` tidak ditemukan. "
            "Jalankan `train_model.py` terlebih dahulu untuk membuat file model."
        )
        st.stop()
    return _load_artifact_cached(os.path.getmtime(MODEL_PATH))


def predict_df(df_in: pd.DataFrame, artifact: dict):
    """Memprediksi cluster (0..3) dan jarak ke tiap centroid terurut."""
    scaler = artifact["scaler"]
    model = artifact["model"]
    peta_label = artifact["peta_label"]
    cluster_names = artifact["cluster_names"]
    centers_sorted = artifact["centers_sorted_std"]

    feat = pd.DataFrame(
        {
            "log_clicks": np.log1p(np.clip(df_in["total_clicks"].astype(float), 0, None)),
            "active_days": np.clip(df_in["active_days"].astype(float), 0, None),
            "submission_rate": np.clip(df_in["submission_rate"].astype(float), 0.0, 1.0),
            "attendance_weekly": np.clip(df_in["attendance_weekly"].astype(float), 0.0, 1.0),
        }
    )

    X_scaled = scaler.transform(feat[artifact["features"]])
    raw_labels = model.predict(X_scaled)
    clusters = np.array([peta_label[int(lbl)] for lbl in raw_labels], dtype=int)
    names = [cluster_names[c] for c in clusters]
    rekom = [CLUSTER_INFO[c]["rekomendasi"] for c in clusters]

    # Jarak Euclidean di ruang standar ke masing-masing centroid (C0..C3)
    distances = np.linalg.norm(X_scaled[:, None, :] - centers_sorted[None, :, :], axis=2)

    return clusters, names, rekom, distances, X_scaled


CLUSTER_COLORS = ["#d62728", "#ff7f0e", "#4C78A8", "#2ca02c"]


def plot_cluster_pca(artifact: dict, X_scaled: np.ndarray, clusters: np.ndarray, is_single: bool = True):
    """Membuat grafik sebaran cluster pada ruang PCA 2D beserta posisi data input."""
    has_full_pca = all(
        k in artifact for k in ("pca", "pca_sample_coords", "pca_sample_clusters", "centers_pca")
    )

    if has_full_pca:
        pca = artifact["pca"]
        sample_coords = artifact["pca_sample_coords"]
        sample_clusters = artifact["pca_sample_clusters"]
        centers_pca = artifact["centers_pca"]
    else:
        # Fallback jika kmeans_model.pkl versi lama belum berisi data PCA
        pca = PCA(n_components=2, random_state=42)
        centers_pca = pca.fit_transform(artifact["centers_sorted_std"])
        sample_coords = None
        sample_clusters = None

    user_coords = pca.transform(X_scaled)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    if sample_coords is not None:
        for i in range(4):
            mask = sample_clusters == i
            ax.scatter(
                sample_coords[mask, 0],
                sample_coords[mask, 1],
                s=14,
                alpha=0.28,
                color=CLUSTER_COLORS[i],
                label=f"C{i} {CLUSTER_INFO[i]['short']}",
            )
    else:
        for i in range(4):
            ax.scatter(
                centers_pca[i, 0],
                centers_pca[i, 1],
                s=180,
                alpha=0.45,
                color=CLUSTER_COLORS[i],
                label=f"C{i} {CLUSTER_INFO[i]['short']}",
            )

    ax.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        marker="X",
        s=180,
        c="#111111",
        edgecolors="white",
        linewidths=1.2,
        zorder=5,
        label="Centroid",
    )

    if is_single:
        c_id = int(clusters[0])
        ax.scatter(
            user_coords[0, 0],
            user_coords[0, 1],
            marker="*",
            s=360,
            c=CLUSTER_COLORS[c_id],
            edgecolors="black",
            linewidths=1.5,
            zorder=6,
            label=f"Input Mahasiswa (C{c_id})",
        )
    else:
        ax.scatter(
            user_coords[:, 0],
            user_coords[:, 1],
            marker="o",
            s=55,
            c=[CLUSTER_COLORS[int(c)] for c in clusters],
            edgecolors="black",
            linewidths=0.9,
            zorder=6,
            label="Data CSV Upload",
        )

    var_ratio = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1f}% varians)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1f}% varians)")
    ax.set_title("Peta Cluster Aktivitas Belajar (PCA 2D)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", frameon=True)
    plt.tight_layout()
    return fig


def plot_cluster_distribution(clusters: np.ndarray):
    """Membuat grafik batang jumlah mahasiswa per cluster untuk hasil batch."""
    counts = pd.Series(clusters).value_counts()
    labels = [f"C{i}\n{CLUSTER_INFO[i]['short']}" for i in range(4)]
    values = [int(counts.get(i, 0)) for i in range(4)]

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    bars = ax.bar(labels, values, color=CLUSTER_COLORS)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylabel("Jumlah Mahasiswa")
    ax.set_title("Distribusi Cluster Hasil Upload")
    ax.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    return fig


def render_banner(cluster_id: int, label_text: str):
    status = CLUSTER_INFO[cluster_id]["status"]
    msg = f"**Cluster {cluster_id} — {label_text}**  \nTingkat Risiko Tertinggal: **{CLUSTER_INFO[cluster_id]['risiko']}**"
    if status == "error":
        st.error(msg)
    elif status == "warning":
        st.warning(msg)
    elif status == "info":
        st.info(msg)
    else:
        st.success(msg)


def main():
    artifact = load_artifact()
    cluster_names = artifact["cluster_names"]
    cluster_profiles = artifact["cluster_profiles"]

    st.title("🎓 Prediksi Cluster Aktivitas Belajar Mahasiswa")
    st.caption(
        "Model K-Means (k = 4) untuk mengelompokkan aktivitas belajar mahasiswa berdasarkan "
        "akses LMS, hari aktif, rasio tugas, dan kehadiran mingguan."
    )

    tab_single, tab_batch = st.tabs(["Prediksi Satuan", "Prediksi Batch (CSV)"])

    # ======================== TAB 1: PREDIKSI SATUAN ========================
    with tab_single:
        # Inisialisasi nilai default input di session_state
        for key, val in PRESETS["Cukup Aktif"].items():
            if key not in st.session_state:
                st.session_state[key] = val

        if "hitung_otomatis" not in st.session_state:
            st.session_state["hitung_otomatis"] = False

        st.markdown("**Coba contoh cepat:**")
        preset_cols = st.columns(4)
        for col, (preset_name, preset_vals) in zip(preset_cols, PRESETS.items()):
            if col.button(preset_name, use_container_width=True):
                for k, v in preset_vals.items():
                    st.session_state[k] = v
                st.session_state["hitung_otomatis"] = False
                st.rerun()

        hitung_otomatis = st.toggle(
            "Hitung rasio tugas & kehadiran dari jumlah tugas dan minggu",
            key="hitung_otomatis",
        )

        col1, col2 = st.columns(2)
        with col1:
            total_clicks = st.number_input(
                "Total Klik LMS",
                min_value=0,
                max_value=50000,
                step=10,
                key="total_clicks",
                help="Jumlah seluruh klik mahasiswa pada materi LMS selama modul berlangsung.",
            )
        with col2:
            active_days = st.number_input(
                "Jumlah Hari Aktif",
                min_value=0,
                max_value=365,
                step=1,
                key="active_days",
                help="Jumlah hari berbeda saat mahasiswa mengakses LMS.",
            )

        if not hitung_otomatis:
            col3, col4 = st.columns(2)
            with col3:
                submission_rate = st.slider(
                    "Rasio Tugas Dikumpulkan (0 – 1)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    key="submission_rate",
                    help="Proporsi tugas yang dikumpulkan dibanding total tugas tersedia.",
                )
            with col4:
                attendance_weekly = st.slider(
                    "Kehadiran Mingguan (0 – 1)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    key="attendance_weekly",
                    help="Proporsi minggu dengan aktivitas LMS dibanding total minggu modul.",
                )
        else:
            c3a, c3b = st.columns(2)
            with c3a:
                n_submitted = st.number_input("Tugas Dikumpulkan", min_value=0, max_value=50, value=5, step=1)
            with c3b:
                n_assess = st.number_input("Total Tugas Modul", min_value=1, max_value=50, value=6, step=1)

            c4a, c4b = st.columns(2)
            with c4a:
                active_weeks = st.number_input("Minggu Aktif di LMS", min_value=0, max_value=60, value=24, step=1)
            with c4b:
                total_weeks = st.number_input("Total Minggu Modul", min_value=1, max_value=60, value=38, step=1)

            submission_rate = min(n_submitted / n_assess, 1.0)
            attendance_weekly = min(active_weeks / total_weeks, 1.0)
            st.caption(
                f"Rasio dihitung otomatis → **submission_rate = {submission_rate:.2f}**, "
                f"**attendance_weekly = {attendance_weekly:.2f}**"
            )

        if st.button("Prediksi Cluster", type="primary", use_container_width=True):
            df_one = pd.DataFrame(
                [
                    {
                        "total_clicks": total_clicks,
                        "active_days": active_days,
                        "submission_rate": submission_rate,
                        "attendance_weekly": attendance_weekly,
                    }
                ]
            )
            clusters, names, _, distances, X_scaled = predict_df(df_one, artifact)
            c_id = int(clusters[0])
            c_name = names[0]

            st.divider()
            st.subheader("Hasil Prediksi")
            render_banner(c_id, c_name)

            st.markdown(f"**Karakteristik Kelompok:** {CLUSTER_INFO[c_id]['ciri']}")
            st.markdown(f"**Rekomendasi Tindakan:** {CLUSTER_INFO[c_id]['rekomendasi']}")

            st.markdown("**Posisi Mahasiswa pada Grafik Cluster:**")
            fig_pca = plot_cluster_pca(artifact, X_scaled, clusters, is_single=True)
            st.pyplot(fig_pca, use_container_width=True)
            plt.close(fig_pca)

            # Perbandingan input dengan rata-rata cluster terpilih
            prof = cluster_profiles[c_id]
            comp_df = pd.DataFrame(
                {
                    "Fitur": ["Total Klik LMS", "Hari Aktif", "Rasio Tugas", "Kehadiran Mingguan"],
                    "Input Mahasiswa": [
                        f"{total_clicks:,}",
                        f"{active_days}",
                        f"{submission_rate:.2f}",
                        f"{attendance_weekly:.2f}",
                    ],
                    f"Rata-rata C{c_id} ({CLUSTER_INFO[c_id]['short']})": [
                        f"{prof['total_clicks']:,.1f}",
                        f"{prof['active_days']:.1f}",
                        f"{prof['submission_rate']:.2f}",
                        f"{prof['attendance_weekly']:.2f}",
                    ],
                }
            )
            st.markdown("**Perbandingan dengan Rata-rata Kelompok:**")
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Jarak ke semua centroid cluster
            dist_df = pd.DataFrame(
                {
                    "Cluster": [f"C{i} — {cluster_names[i]}" for i in range(4)],
                    "Jarak ke Centroid": np.round(distances[0], 3),
                }
            ).sort_values("Jarak ke Centroid")
            with st.expander("Lihat jarak ke semua pusat cluster (centroid)"):
                st.dataframe(dist_df, use_container_width=True, hide_index=True)

    # ======================== TAB 2: PREDIKSI BATCH (CSV) ========================
    with tab_batch:
        st.markdown(
            "Upload file CSV yang berisi kolom wajib: "
            "`total_clicks`, `active_days`, `submission_rate`, `attendance_weekly`. "
            "Kolom tambahan seperti `id_student` atau `nama` akan tetap dipertahankan."
        )

        template_df = pd.DataFrame(
            [
                {"id_student": "MHS001", "total_clicks": 5, "active_days": 1, "submission_rate": 0.00, "attendance_weekly": 0.03},
                {"id_student": "MHS002", "total_clicks": 320, "active_days": 19, "submission_rate": 0.20, "attendance_weekly": 0.25},
                {"id_student": "MHS003", "total_clicks": 980, "active_days": 54, "submission_rate": 0.90, "attendance_weekly": 0.65},
                {"id_student": "MHS004", "total_clicks": 3300, "active_days": 140, "submission_rate": 1.00, "attendance_weekly": 0.95},
            ]
        )
        st.download_button(
            label="Download Contoh Template CSV",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_input_mahasiswa.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
        if uploaded is not None:
            try:
                df_upload = pd.read_csv(uploaded)
            except Exception as e:
                st.error(f"Gagal membaca file CSV: {e}")
                st.stop()

            missing = [c for c in REQUIRED_COLS if c not in df_upload.columns]
            if missing:
                st.error(f"Kolom berikut belum ada di CSV: {', '.join(missing)}")
            else:
                if df_upload[REQUIRED_COLS].isna().any().any():
                    st.warning("Ditemukan nilai kosong pada kolom fitur; otomatis diisi dengan 0.")
                    df_clean = df_upload.copy()
                    df_clean[REQUIRED_COLS] = df_clean[REQUIRED_COLS].fillna(0)
                else:
                    df_clean = df_upload.copy()

                clusters, names, rekom, _, X_scaled = predict_df(df_clean, artifact)
                df_result = df_upload.copy()
                df_result["cluster"] = clusters
                df_result["kelompok"] = names
                df_result["rekomendasi"] = rekom

                st.success(f"Berhasil memprediksi **{len(df_result):,}** baris data mahasiswa.")

                # Ringkasan jumlah per cluster
                counts = pd.Series(clusters).value_counts()
                metric_cols = st.columns(4)
                for i, col in enumerate(metric_cols):
                    col.metric(f"C{i} {CLUSTER_INFO[i]['short']}", int(counts.get(i, 0)))

                gcol1, gcol2 = st.columns([1, 1.35])
                with gcol1:
                    fig_bar = plot_cluster_distribution(clusters)
                    st.pyplot(fig_bar, use_container_width=True)
                    plt.close(fig_bar)
                with gcol2:
                    fig_pca_batch = plot_cluster_pca(artifact, X_scaled, clusters, is_single=False)
                    st.pyplot(fig_pca_batch, use_container_width=True)
                    plt.close(fig_pca_batch)

                st.dataframe(df_result, use_container_width=True, hide_index=True)

                st.download_button(
                    label="Download Hasil Prediksi (CSV)",
                    data=df_result.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_cluster.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
