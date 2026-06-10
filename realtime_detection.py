import cv2
import joblib
import numpy as np

from preprosesing import preprocess_frame
from preprosesing import extract_features

# =========================
# LOAD MODEL
# =========================

model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# =========================
# OPEN WEBCAM
# =========================

cap = cv2.VideoCapture(0)

# =========================
# MAIN LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # flip mirror
    frame = cv2.flip(frame, 1)

    # =========================
    # ROI AREA
    # =========================

    x1, y1 = 300, 100
    x2, y2 = 600, 400

    roi = frame[y1:y2, x1:x2]

    # =========================
    # PREPROCESSING
    # =========================

    result = preprocess_frame(roi)

    if result is not None:

        original, mask = result

        # =========================
        # FEATURE EXTRACTION
        # =========================

        features = extract_features(mask)

        if features is not None:

            # convert ke numpy
            features = np.array(features).reshape(1, -1)

            # =========================
            # NORMALISASI
            # =========================

            features = scaler.transform(features)

            # =========================
            # PREDIKSI
            # =========================

            prediction = model.predict(features)

            label = label_encoder.inverse_transform(prediction)[0]

            # =========================
            # TAMPILKAN HASIL
            # =========================

            cv2.putText(
                frame,
                f"Gesture: {label}",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3
            )

        # tampilkan mask
        cv2.imshow("Mask", mask)

    # =========================
    # DRAW ROI
    # =========================

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # tampilkan frame
    cv2.imshow("Realtime Gesture Recognition", frame)

    # exit
    key = cv2.waitKey(1)

    if key == 27:
        break

# =========================
# RELEASE
# =========================

cap.release()

cv2.destroyAllWindows()