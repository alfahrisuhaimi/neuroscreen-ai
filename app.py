import os
import warnings
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"

DEFAULT_FEATURES = [
    "ADL", "FunctionalAssessment", "MMSE", "DietQuality", "CholesterolTotal",
    "BehavioralProblems", "CholesterolTriglycerides", "SleepQuality",
    "MemoryComplaints", "TG_HDL_Index", "BMI", "PhysicalActivity",
    "AlcoholConsumption", "CholesterolLDL", "DiastolicBP",
]


def load_models_and_features():
    """Load saved .pkl models; fallback to deterministic retrain if sklearn version differs on cloud."""
    try:
        with open(BASE_DIR / "model_features.pkl", "rb") as f:
            feats = pickle.load(f)
        with open(BASE_DIR / "alz_knn_model.pkl", "rb") as f:
            knn = pickle.load(f)
        with open(BASE_DIR / "alz_nb_model.pkl", "rb") as f:
            nb = pickle.load(f)
        # Smoke test prediction compatibility
        dummy = pd.DataFrame([{k: 0.0 for k in feats}])[feats]
        knn.predict_proba(dummy)
        nb.predict_proba(dummy)
        return knn, nb, feats
    except Exception as exc:
        print(f"[NeuroScreen-AI] Info: melatih ulang model identik untuk kompatibilitas environment ({exc})")
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.naive_bayes import GaussianNB

        df = pd.read_csv(BASE_DIR / "dataset" / "alzheimers_disease_data.csv")
        df = df.drop(["DoctorInCharge", "PatientID"], axis=1)
        df["BP_interaction"] = df["SystolicBP"] - df["DiastolicBP"]
        df["Cholesterol_Ratio"] = df["CholesterolLDL"] / df["CholesterolHDL"]
        df["TG_HDL_Index"] = df["CholesterolTriglycerides"] / df["CholesterolHDL"]

        feats = DEFAULT_FEATURES
        X_train, _, y_train, _ = train_test_split(
            df[feats], df["Diagnosis"], test_size=0.3, random_state=123, stratify=df["Diagnosis"]
        )
        knn = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=5))])
        knn.fit(X_train, y_train)
        nb = GaussianNB()
        nb.fit(X_train, y_train)
        return knn, nb, feats


knn_model, nb_model, model_features = load_models_and_features()

app = Flask(__name__)

# Valid ranges & metadata for the 15 model features
FEATURE_INFO = {
    "MMSE": {"label": "Skor MMSE", "min": 0.0, "max": 30.0, "unit": "poin"},
    "FunctionalAssessment": {"label": "Functional Assessment", "min": 0.0, "max": 10.0, "unit": "poin"},
    "ADL": {"label": "Activities of Daily Living (ADL)", "min": 0.0, "max": 10.0, "unit": "poin"},
    "MemoryComplaints": {"label": "Keluhan Memori", "min": 0, "max": 1, "unit": "biner"},
    "BehavioralProblems": {"label": "Masalah Perilaku", "min": 0, "max": 1, "unit": "biner"},
    "DiastolicBP": {"label": "Tekanan Darah Diastolik", "min": 50.0, "max": 130.0, "unit": "mmHg"},
    "CholesterolTotal": {"label": "Kolesterol Total", "min": 100.0, "max": 350.0, "unit": "mg/dL"},
    "CholesterolLDL": {"label": "Kolesterol LDL", "min": 40.0, "max": 250.0, "unit": "mg/dL"},
    "CholesterolTriglycerides": {"label": "Trigliserida", "min": 40.0, "max": 450.0, "unit": "mg/dL"},
    "TG_HDL_Index": {"label": "Indeks TG/HDL", "min": 0.5, "max": 25.0, "unit": "rasio"},
    "BMI": {"label": "Indeks Massa Tubuh (BMI)", "min": 14.0, "max": 45.0, "unit": "kg/m²"},
    "DietQuality": {"label": "Kualitas Diet", "min": 0.0, "max": 10.0, "unit": "skor"},
    "SleepQuality": {"label": "Kualitas Tidur", "min": 4.0, "max": 10.0, "unit": "skor"},
    "PhysicalActivity": {"label": "Aktivitas Fisik", "min": 0.0, "max": 10.0, "unit": "jam/mgg"},
    "AlcoholConsumption": {"label": "Konsumsi Alkohol", "min": 0.0, "max": 20.0, "unit": "unit/mgg"},
}

MODEL_METRICS = {
    "dataset": {
        "total_patients": 2149,
        "non_alzheimer": 1389,
        "alzheimer": 760,
        "train_size": 1504,
        "test_size": 645,
        "selected_features": len(model_features),
        "feature_names": model_features,
    },
    "comparison": [
        {
            "model": "K-NN (35 Fitur)",
            "accuracy": 71.94,
            "precision": 64.60,
            "recall": 45.61,
            "specificity": 86.33,
            "f1": 53.47,
            "roc_auc": 0.7403,
            "is_saved": False,
        },
        {
            "model": "Gaussian Naïve Bayes (35 Fitur)",
            "accuracy": 79.69,
            "precision": 71.00,
            "recall": 71.93,
            "specificity": 83.93,
            "f1": 71.46,
            "roc_auc": 0.8668,
            "is_saved": False,
        },
        {
            "model": "K-NN (k=5, 15 Fitur)",
            "accuracy": 82.17,
            "precision": 76.04,
            "recall": 72.37,
            "specificity": 87.53,
            "f1": 74.16,
            "roc_auc": 0.8696,
            "is_saved": True,
        },
        {
            "model": "Gaussian Naïve Bayes (15 Fitur)",
            "accuracy": 80.93,
            "precision": 73.54,
            "recall": 71.93,
            "specificity": 85.85,
            "f1": 72.73,
            "roc_auc": 0.8872,
            "is_saved": True,
        },
    ],
    "cv5": {
        "knn": {"accuracy": "80,32 ± 1,12%", "precision": "74,56 ± 2,46%", "recall": "67,50 ± 3,29%", "f1": "70,78 ± 1,87%", "roc_auc": "85,41 ± 1,24%"},
        "gnb": {"accuracy": "81,06 ± 2,25%", "precision": "74,83 ± 4,57%", "recall": "70,39 ± 1,50%", "f1": "72,50 ± 2,73%", "roc_auc": "88,68 ± 2,30%"},
    },
}


def build_clinical_highlights(vals):
    """Return human-readable clinical & cognitive risk highlights."""
    highlights = []
    if vals["MMSE"] < 15:
        highlights.append({"level": "high", "text": f"Skor MMSE rendah ({vals['MMSE']:.1f}/30) mengindikasikan penurunan kognitif bermakna."})
    elif vals["MMSE"] < 24:
        highlights.append({"level": "medium", "text": f"Skor MMSE moderat ({vals['MMSE']:.1f}/30) memerlukan pemantauan fungsi kognitif."})
    else:
        highlights.append({"level": "low", "text": f"Skor MMSE baik ({vals['MMSE']:.1f}/30) menunjukkan fungsi kognitif relatif terjaga."})

    if vals["FunctionalAssessment"] < 4.5:
        highlights.append({"level": "high", "text": f"Skor Functional Assessment rendah ({vals['FunctionalAssessment']:.1f}/10), berkorelasi kuat dengan risiko Alzheimer."})
    elif vals["FunctionalAssessment"] >= 7.0:
        highlights.append({"level": "low", "text": f"Skor Functional Assessment baik ({vals['FunctionalAssessment']:.1f}/10)."})

    if vals["ADL"] < 4.5:
        highlights.append({"level": "high", "text": f"Kemandirian aktivitas harian (ADL = {vals['ADL']:.1f}/10) mengalami penurunan."})
    elif vals["ADL"] >= 7.0:
        highlights.append({"level": "low", "text": f"Kemandirian aktivitas harian (ADL = {vals['ADL']:.1f}/10) sangat baik."})

    if int(vals["MemoryComplaints"]) == 1:
        highlights.append({"level": "high", "text": "Terdapat keluhan memori aktif (prevalensi 3,2× lebih tinggi pada kelompok Alzheimer)."})
    if int(vals["BehavioralProblems"]) == 1:
        highlights.append({"level": "high", "text": "Terdapat masalah perilaku yang menyertai perubahan kognitif."})

    if vals["TG_HDL_Index"] >= 5.0:
        highlights.append({"level": "medium", "text": f"Indeks TG/HDL tinggi ({vals['TG_HDL_Index']:.2f}), menandakan faktor risiko kardiometabolik."})

    return highlights[:5]


@app.route("/")
def index():
    return render_template("index.html", features=model_features)


@app.route("/figures/<path:filename>")
def serve_figure(filename):
    return send_from_directory(FIGURES_DIR, filename)


@app.route("/api/metrics")
def api_metrics():
    return jsonify(MODEL_METRICS)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Body JSON tidak valid."}), 400

    # Auto-compute TG_HDL_Index if HDL is provided and TG_HDL_Index is omitted
    if "TG_HDL_Index" not in payload and "CholesterolTriglycerides" in payload and "CholesterolHDL" in payload:
        hdl = float(payload["CholesterolHDL"])
        if hdl <= 0:
            return jsonify({"error": "Nilai CholesterolHDL harus lebih besar dari 0."}), 400
        payload["TG_HDL_Index"] = float(payload["CholesterolTriglycerides"]) / hdl

    missing = [feat for feat in model_features if feat not in payload]
    if missing:
        return jsonify({"error": f"Fitur berikut belum diisi: {', '.join(missing)}"}), 400

    try:
        vals = {feat: float(payload[feat]) for feat in model_features}
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Format angka tidak valid: {exc}"}), 400

    input_df = pd.DataFrame([vals])[model_features]

    knn_pred = int(knn_model.predict(input_df)[0])
    knn_probs = knn_model.predict_proba(input_df)[0]
    knn_prob_alz = round(float(knn_probs[1]) * 100, 2)

    nb_pred = int(nb_model.predict(input_df)[0])
    nb_probs = nb_model.predict_proba(input_df)[0]
    nb_prob_alz = round(float(nb_probs[1]) * 100, 2)

    avg_prob = round((knn_prob_alz + nb_prob_alz) / 2, 2)

    if knn_pred == 1 and nb_pred == 1:
        if avg_prob >= 75:
            consensus = {
                "level": "high",
                "title": "Risiko Tinggi Terindikasi Alzheimer",
                "summary": "Kedua model (K-NN dan Gaussian Naïve Bayes) sepakat memprediksi indikasi risiko tinggi. Disarankan konsultasi dan evaluasi neurologis lanjutan.",
            }
        else:
            consensus = {
                "level": "medium",
                "title": "Risiko Sedang–Tinggi (Perlu Evaluasi Lanjutan)",
                "summary": "Kedua model memprediksi indikasi Alzheimer pada tingkat keyakinan moderat. Dianjurkan pemeriksaan kognitif komprehensif oleh tenaga medis.",
            }
    elif knn_pred == 0 and nb_pred == 0:
        consensus = {
            "level": "low",
            "title": "Risiko Rendah (Non-Alzheimer)",
            "summary": "Kedua model sepakat tidak menemukan indikasi risiko tinggi penyakit Alzheimer. Pertahankan pola hidup sehat dan pemantauan berkala.",
        }
    else:
        consensus = {
            "level": "medium",
            "title": "Hasil Berbeda (Kasus Borderline)",
            "summary": "K-NN dan Gaussian Naïve Bayes memberikan klasifikasi berbeda. Kasus berada di zona batas sehingga perlu observasi klinis lebih lanjut.",
        }

    return jsonify({
        "knn": {
            "prediction": knn_pred,
            "label": "Terindikasi Alzheimer" if knn_pred == 1 else "Non-Alzheimer",
            "prob_alzheimer": knn_prob_alz,
            "prob_non_alzheimer": round(float(knn_probs[0]) * 100, 2),
        },
        "gnb": {
            "prediction": nb_pred,
            "label": "Terindikasi Alzheimer" if nb_pred == 1 else "Non-Alzheimer",
            "prob_alzheimer": nb_prob_alz,
            "prob_non_alzheimer": round(float(nb_probs[0]) * 100, 2),
        },
        "average_risk": avg_prob,
        "consensus": consensus,
        "highlights": build_clinical_highlights(vals),
        "input_used": vals,
    })


if __name__ == "__main__":
    import socket
    port = int(os.environ.get("PORT", 5000))
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        lan_ip = s.getsockname()[0]
        s.close()
    except Exception:
        lan_ip = socket.gethostbyname(socket.gethostname())
    print("NeuroScreen-AI berjalan:")
    print(f"  - Di laptop : http://127.0.0.1:{port}")
    print(f"  - Di HP/WiFi: http://{lan_ip}:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
