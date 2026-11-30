
import os
import numpy as np
import pandas as pd
import joblib

from features import extract_features

from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PATH DATASET
# ==========================================

DATASET_PATH = "dataset/Audio_Speech_Actors_01-24"

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ==========================================
# 2. LABEL EMOSI
# ==========================================

emotion_labels = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

# ==========================================
# 3. EKSTRAKSI FITUR DATASET
# ==========================================

X = []
y = []
groups = []

print("Memulai ekstraksi fitur...")

for actor_folder in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor_folder)

    if not os.path.isdir(actor_path):
        continue

    actor_id = int(actor_folder.split("_")[1])

    for file in sorted(os.listdir(actor_path)):

        if not file.endswith(".wav"):
            continue

        emotion_code = file.split("-")[2]

        audio_path = os.path.join(actor_path, file)

        try:
            features = extract_features(audio_path)

            X.append(features)
            y.append(emotion_labels[emotion_code])
            groups.append(actor_id)

        except Exception as e:
            print(f"Gagal membaca {file}: {e}")

print("Ekstraksi selesai!")

X = np.array(X)
y = np.array(y)
groups = np.array(groups)

print("Jumlah data:", len(X))
print("Jumlah fitur:", X.shape[1])

# Simpan fitur ke CSV agar bisa digunakan kembali
df = pd.DataFrame(X)
df["emotion"] = y
df["actor"] = groups

df.to_csv("results/features.csv", index=False)

# ==========================================
# 4. PEMBAGIAN DATA TRAIN DAN TEST
# ==========================================

train_mask = groups <= 20
test_mask = groups > 20

X_train = X[train_mask]
y_train = y[train_mask]
groups_train = groups[train_mask]

X_test = X[test_mask]
y_test = y[test_mask]

print("\nData Training:", len(X_train))
print("Data Testing:", len(X_test))

# ==========================================
# 5. CROSS VALIDATION
# ==========================================

cv = GroupKFold(n_splits=5)

# ==========================================
# 6. MODEL SVM
# ==========================================

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC())
])

svm_params = {
    "model__C": [0.1, 1, 10, 100],
    "model__gamma": ["scale", 0.001, 0.01, 0.1],
    "model__kernel": ["rbf"]
}

svm_search = GridSearchCV(
    svm_pipeline,
    svm_params,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

# ==========================================
# 7. MODEL RANDOM FOREST
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)

# ==========================================
# 8. MODEL KNN
# ==========================================

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(n_neighbors=5))
])

# ==========================================
# 9. TRAINING & CROSS VALIDATION
# ==========================================

models = {
    "SVM": svm_search,
    "Random Forest": rf_model,
    "KNN": knn_pipeline
}

results = {}

print("\nMemulai training dan cross validation...")

for name, model in models.items():

    print(f"\nTraining {name}...")

    if name == "SVM":

        model.fit(X_train, y_train, groups=groups_train)

        cv_score = model.best_score_

        print("Parameter terbaik:", model.best_params_)

        trained_model = model.best_estimator_

    else:

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            groups=groups_train,
            scoring="f1_macro",
            n_jobs=-1
        )

        cv_score = scores.mean()

        model.fit(X_train, y_train)

        trained_model = model

    # Evaluasi data test
    y_pred = trained_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    results[name] = {
        "CV Macro F1": cv_score,
        "Test Accuracy": accuracy,
        "Test Macro F1": macro_f1,
        "Model": trained_model
    }

    print("CV Macro F1:", round(cv_score, 4))
    print("Test Accuracy:", round(accuracy, 4))
    print("Test Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Simpan confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=list(emotion_labels.values())
    )

    cm_df = pd.DataFrame(
        cm,
        index=list(emotion_labels.values()),
        columns=list(emotion_labels.values())
    )

    cm_df.to_csv(f"results/confusion_matrix_{name.replace(' ', '_')}.csv")

# ==========================================
# 10. PERBANDINGAN MODEL
# ==========================================

comparison = pd.DataFrame([
    {
        "Model": name,
        "CV Macro F1": data["CV Macro F1"],
        "Test Accuracy": data["Test Accuracy"],
        "Test Macro F1": data["Test Macro F1"]
    }
    for name, data in results.items()
])

comparison = comparison.sort_values(
    by="CV Macro F1",
    ascending=False
)

print("\n===== PERBANDINGAN MODEL =====")
print(comparison)

comparison.to_csv("results/model_comparison.csv", index=False)

# ==========================================
# 11. SIMPAN MODEL TERBAIK
# ==========================================

best_name = comparison.iloc[0]["Model"]

best_model = results[best_name]["Model"]

joblib.dump(best_model, "models/best_model.pkl")

joblib.dump(
    list(emotion_labels.values()),
    "models/labels.pkl"
)

print("\nModel terbaik:", best_name)
print("Model berhasil disimpan!")
print("Lokasi: models/best_model.pkl")
