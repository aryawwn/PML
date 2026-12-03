"""
Script untuk melatih dan menyimpan model K-Means (k=4) beserta StandardScaler
sesuai notebook Kelompok1_MiniProject8_MachineLearning.ipynb.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

RANDOM_STATE = 42
K_FINAL = 4
DATA_DIR = "DatasetKaggle"
OUTPUT_MODEL = "kmeans_model.pkl"

FITUR = ["log_clicks", "active_days", "submission_rate", "attendance_weekly"]
NAMA_KELOMPOK = [
    "Dormant (hampir tidak aktif)",
    "Pasif (aktivitas rendah)",
    "Cukup aktif (menengah)",
    "Sangat aktif (rajin)",
]


def main():
    courses = pd.read_csv(os.path.join(DATA_DIR, "courses.csv"))
    assessments = pd.read_csv(os.path.join(DATA_DIR, "assessments.csv"))
    student_info = pd.read_csv(os.path.join(DATA_DIR, "studentInfo.csv"))
    student_assessment = pd.read_csv(os.path.join(DATA_DIR, "studentAssessment.csv"))

    vle_dtypes = {
        "code_module": "category",
        "code_presentation": "category",
        "id_student": "int32",
        "id_site": "int32",
        "date": "int16",
        "sum_click": "int16",
    }
    vle_file = next(
        f for f in ["studentVle.csv", "studentVle_1.csv"]
        if os.path.exists(os.path.join(DATA_DIR, f))
    )
    student_vle = pd.read_csv(os.path.join(DATA_DIR, vle_file), dtype=vle_dtypes)

    key = ["id_student", "code_module", "code_presentation"]

    # Agregasi aktivitas LMS
    sv_week = (student_vle["date"] // 7).astype("int16")
    lms = (
        student_vle.assign(week=sv_week)
        .groupby(key, observed=True)
        .agg(
            total_clicks=("sum_click", "sum"),
            active_days=("date", "nunique"),
            active_weeks=("week", "nunique"),
        )
        .reset_index()
    )
    for c in ["code_module", "code_presentation"]:
        lms[c] = lms[c].astype(str)

    # Agregasi tugas (selain Exam)
    sa = student_assessment.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "assessment_type"]],
        on="id_assessment",
        how="left",
    )
    tugas = sa[sa["assessment_type"] != "Exam"]
    sub = (
        tugas.groupby(key)
        .agg(n_submitted=("id_assessment", "nunique"))
        .reset_index()
    )
    n_assess = (
        assessments[assessments["assessment_type"] != "Exam"]
        .groupby(["code_module", "code_presentation"])["id_assessment"]
        .nunique()
        .rename("n_assess")
        .reset_index()
    )

    # Gabungkan fitur per mahasiswa-modul-presentasi
    df = (
        student_info[key]
        .merge(courses, on=["code_module", "code_presentation"], how="left")
        .merge(n_assess, on=["code_module", "code_presentation"], how="left")
        .merge(lms, on=key, how="left")
        .merge(sub, on=key, how="left")
    )
    for c in ["total_clicks", "active_days", "active_weeks", "n_submitted"]:
        df[c] = df[c].fillna(0)

    n_weeks = np.ceil(df["module_presentation_length"] / 7)
    df["attendance_weekly"] = (df["active_weeks"] / n_weeks).clip(upper=1)
    df["submission_rate"] = (df["n_submitted"] / df["n_assess"]).clip(upper=1)
    df["log_clicks"] = np.log1p(df["total_clicks"])

    # Standardisasi & latih K-Means
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FITUR])

    model = KMeans(
        n_clusters=K_FINAL,
        init="k-means++",
        n_init=30,
        max_iter=500,
        random_state=RANDOM_STATE,
    )
    model.fit(X)

    # Urutkan label cluster dari paling pasif (0) ke paling aktif (3)
    skor_pusat = pd.Series(model.cluster_centers_.mean(axis=1))
    urutan = skor_pusat.sort_values().index.tolist()
    peta_label = {int(lama): int(baru) for baru, lama in enumerate(urutan)}

    df["cluster"] = pd.Series(model.labels_, index=df.index).map(peta_label)

    # Profil rata-rata tiap cluster untuk referensi di aplikasi
    profil_raw = (
        df.groupby("cluster")
        .agg(
            jumlah=("id_student", "size"),
            total_clicks=("total_clicks", "mean"),
            active_days=("active_days", "mean"),
            submission_rate=("submission_rate", "mean"),
            attendance_weekly=("attendance_weekly", "mean"),
        )
        .round(2)
    )
    profil_raw["persen"] = (profil_raw["jumlah"] / len(df) * 100).round(1)

    # PCA 2D untuk visualisasi posisi cluster di aplikasi
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca.fit_transform(X)
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(X), size=min(2500, len(X)), replace=False)

    centers_sorted_std = model.cluster_centers_[urutan]

    artifact = {
        "scaler": scaler,
        "model": model,
        "pca": pca,
        "features": FITUR,
        "peta_label": peta_label,
        "urutan": [int(i) for i in urutan],
        "cluster_names": NAMA_KELOMPOK,
        "cluster_profiles": profil_raw.to_dict(orient="index"),
        "centers_sorted_std": centers_sorted_std,
        "centers_pca": pca.transform(centers_sorted_std),
        "pca_sample_coords": Z[sample_idx].astype(np.float32),
        "pca_sample_clusters": df["cluster"].values[sample_idx].astype(np.int8),
    }

    joblib.dump(artifact, OUTPUT_MODEL)
    print(f"Model berhasil disimpan ke {OUTPUT_MODEL} ({os.path.getsize(OUTPUT_MODEL):,} bytes)")
    print(f"Inertia : {model.inertia_:.1f}")
    print("Ukuran tiap cluster (terurut 0..3):")
    for idx, row in profil_raw.iterrows():
        print(
            f"  C{idx} {NAMA_KELOMPOK[idx]:30s} | n={int(row['jumlah']):5d} ({row['persen']:4.1f}%) | "
            f"klik={row['total_clicks']:7.2f} | hari={row['active_days']:6.2f} | "
            f"tugas={row['submission_rate']:.2f} | hadir={row['attendance_weekly']:.2f}"
        )


if __name__ == "__main__":
    main()
