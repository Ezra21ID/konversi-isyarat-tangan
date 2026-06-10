import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

from sklearn.svm import SVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# =========================
# LOAD CSV
# =========================

df = pd.read_csv("sign_palm_project/gesture_features2.csv")

print(df.head())

# =========================
# FEATURE DAN LABEL
# =========================

X = df.drop("label", axis=1)

y = df["label"]

# =========================
# LABEL ENCODING
# =========================

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# NORMALISASI
# =========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# =========================
# TRAIN SVM
# =========================

model = SVC(
    kernel='rbf',
    C=100,
    gamma='scale',
)

print("\nTraining SVM...")

model.fit(X_train, y_train)

print("Training selesai!")

# =========================
# PREDIKSI
# =========================

y_pred = model.predict(X_test)

# =========================
# EVALUASI
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print(f"Akurasi: {accuracy * 100:.2f}%")
print("================================")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )
)

print("\nConfusion Matrix:\n")

print(confusion_matrix(y_test, y_pred))

# =========================
# SAVE MODEL
# =========================

joblib.dump(model, "svm_model.pkl")

joblib.dump(scaler, "scaler.pkl")

joblib.dump(label_encoder, "label_encoder.pkl")

print("\nModel berhasil disimpan!")