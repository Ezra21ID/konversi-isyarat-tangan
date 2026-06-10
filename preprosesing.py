import cv2
import numpy as np
import math
import csv
import os

# from demo_feature_extraction import extract_features

def preprocess_image(image_path):
    

    image = cv2.imread(image_path)

    # cek apakah gambar berhasil dibaca
    if image is None:
        print("Gambar gagal dibaca")
        return

    print("Gambar berhasil dibaca")

    image = cv2.resize(image, (300, 300))

    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # optional: gunakan morfologi untuk membersihkan noise pada mask
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)
   
    return image, mask

def extract_features(mask):

    features = []

    # cari contour
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # jika tidak ada contour
    if len(contours) == 0:
        return None

    # ambil contour terbesar
    cnt = max(contours, key=cv2.contourArea)

    # =========================
    # BASIC FEATURES
    # =========================

    area = cv2.contourArea(cnt)

    perimeter = cv2.arcLength(cnt, True)

    # hindari error
    if perimeter == 0:
        return None

    # convex hull
    hull = cv2.convexHull(cnt)

    hull_area = cv2.contourArea(hull)

    if hull_area == 0:
        return None

    # solidity
    solidity = float(area) / hull_area

    # bounding rectangle
    x, y, w, h = cv2.boundingRect(cnt)

    aspect_ratio = float(w) / h

    rect_area = w * h

    extent = float(area) / rect_area

    # circularity
    circularity = (4 * np.pi * area) / (perimeter * perimeter)

    # =========================
    # CONVEXITY DEFECTS
    # =========================

    hull2 = cv2.convexHull(cnt, returnPoints=False)

    defects = None

    try:
        defects = cv2.convexityDefects(cnt, hull2)
    except:
        defects = None

    finger_count = 0
    defect_count = 0

    if defects is not None:

        defect_count = defects.shape[0]

        for i in range(defects.shape[0]):

            s, e, f, d = defects[i, 0]

            # abaikan defect yang terlalu kecil
            if d < 10000:
                continue

            start = tuple(cnt[s][0])
            end = tuple(cnt[e][0])
            far = tuple(cnt[f][0])

            # panjang sisi segitiga
            a = math.dist(start, end)
            b = math.dist(start, far)
            c = math.dist(end, far)

            # cosine rule
            angle = math.acos(
                (b**2 + c**2 - a**2) / (2 * b * c + 1e-5)
            ) * 57

            # hitung jari
            if angle <= 90 and d > 10000:
                finger_count += 1

    # =========================
    # HU MOMENTS
    # =========================

    moments = cv2.moments(cnt)

    hu = cv2.HuMoments(moments)

    hu_features = []

    for h in hu:
        # hu_features.append(h[0])
        value = -np.sign(h[0]) * np.log10(abs(h[0]) + 1e-10)
        hu_features.append(value)

    # =========================
    # FEATURE VECTOR
    # =========================

    features = [
        area,
        perimeter,
        hull_area,
        solidity,
        aspect_ratio,
        extent,
        circularity,
        finger_count,
        defect_count
    ]

    # tambahkan hu moments
    features.extend(hu_features)

    return features

# =========================
# PATH DATASET
# =========================

DATASET_PATH = "sign_palm_project/train"

# =========================
# OUTPUT CSV
# =========================

OUTPUT_CSV = "sign_palm_project/gesture_features.csv"

# =========================
# HEADER CSV
# =========================

header = [
    "area",
    "perimeter",
    "hull_area",
    "solidity",
    "aspect_ratio",
    "extent",
    "circularity",
    "finger_count",
    "defect_count",

    "hu1",
    "hu2",
    "hu3",
    "hu4",
    "hu5",
    "hu6",
    "hu7",

    "label"
]

# =========================
# SIMPAN DATA
# =========================

data_rows = []

# =========================
# LOOP SETIAP FOLDER
# =========================

for label in os.listdir(DATASET_PATH):

    label_path = os.path.join(DATASET_PATH, label)

    # skip jika bukan folder
    if not os.path.isdir(label_path):
        continue

    print(f"\nProcessing label: {label}")

    # =========================
    # LOOP SEMUA GAMBAR
    # =========================

    for image_name in os.listdir(label_path):

        image_path = os.path.join(label_path, image_name)

        try:

            # preprocessing
            result = preprocess_image(image_path)

            if result is None:
                continue

            original, mask = result

            # feature extraction
            features = extract_features(mask)

            if features is None:
                continue

            # tambah label
            features.append(label)

            # simpan row
            data_rows.append(features)

            print(f"Processed: {image_name}")

        except Exception as e:

            print(f"Error: {image_name}")
            print(e)
    
    
def preprocess_frame(frame):

    # resize
    frame = cv2.resize(frame, (300, 300))

    # blur
    blur = cv2.GaussianBlur(frame, (5, 5), 0)

    # convert ke HSV
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # skin segmentation
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    # masking
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # morphology
    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.dilate(mask, kernel, iterations=2)

    mask = cv2.GaussianBlur(mask, (5, 5), 100)

    return frame, mask

# =========================
# SAVE CSV
# =========================

with open(OUTPUT_CSV, mode="w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(header)

    writer.writerows(data_rows)

print("\n================================")
print("DATASET CSV BERHASIL DIBUAT")
print(f"Total data: {len(data_rows)}")
print("================================")

# original, mask = preprocess_image("sign_palm_project/Citra BISINDO/A/wall white (1).jpg")
# features = extract_features(mask)
print(features)
# cv2.imshow("Original", original)
# cv2.imshow("Mask", mask)
# cv2.waitKey(0)
# cv2.destroyAllWindows()