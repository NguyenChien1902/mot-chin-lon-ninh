"""
Script huấn luyện 4 mô hình ML (MLP, SVM, Random Forest, Logistic Regression)
trên tập dữ liệu cân bằng SMOTE-Tomek (train_data_smotetomek.csv)
Đánh giá trên tập Validation (2.031 mẫu) và Test (2.032 mẫu).
"""
import zipfile
import json
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

ZIP_PATH = Path(r"E:\học Máy\TraningDatasetHocMay-main.zip")
OUT_JSON = Path(r"E:\học Máy\dry_bean_classifier\models\smotetomek_evaluation.json")

FEATURE_COLS = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"
]

print(">>> [1/4] Nạp dữ liệu từ file zip...")
with zipfile.ZipFile(ZIP_PATH, 'r') as z:
    with z.open("TraningDatasetHocMay-main/data/processed/train_data_smotetomek.csv") as f:
        train_df = pd.read_csv(f)
    with z.open("TraningDatasetHocMay-main/data/processed/validation_data.csv") as f:
        val_df = pd.read_csv(f)
    with z.open("TraningDatasetHocMay-main/data/processed/test_data.csv") as f:
        test_df = pd.read_csv(f)

print(f"    Train (SMOTE-Tomek): {train_df.shape}")
print(f"    Validation:          {val_df.shape}")
print(f"    Test:                {test_df.shape}")

print("\n>>> [2/4] Chuẩn hóa đặc trưng (StandardScaler)...")
scaler = StandardScaler()
X_train = scaler.fit_transform(train_df[FEATURE_COLS])
X_val   = scaler.transform(val_df[FEATURE_COLS])
X_test  = scaler.transform(test_df[FEATURE_COLS])

le = LabelEncoder()
y_train = le.fit_transform(train_df["Class"])
y_val   = le.transform(val_df["Class"])
y_test  = le.transform(test_df["Class"])
classes = list(le.classes_)
print(f"    Danh sách lớp ({len(classes)}): {classes}")

print("\n>>> [3/4] Khởi tạo 4 mô hình theo chuẩn dự án...")
models = {
    "MLP": MLPClassifier(
        hidden_layer_sizes=(256, 128), activation="relu",
        alpha=1e-4, learning_rate_init=1e-3, max_iter=500,
        early_stopping=True, random_state=42
    ),
    "SVM": SVC(
        kernel="rbf", probability=True, random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=400, max_depth=None, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    "LogisticRegression": LogisticRegression(
        max_iter=2000, random_state=42
    )
}

results = {
    "train_samples": len(train_df),
    "validation_samples": len(val_df),
    "test_samples": len(test_df),
    "classes": classes,
    "models": {}
}

print("\n>>> [4/4] Bắt đầu huấn luyện và đánh giá từng mô hình...")
for name, model in models.items():
    print(f"\n--- Đang huấn luyện: {name} ---")
    model.fit(X_train, y_train)

    # Đánh giá trên Validation
    y_val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    val_p, val_r, val_f1, _ = precision_recall_fscore_support(y_val, y_val_pred, average="weighted", zero_division=0)
    val_macro_p, val_macro_r, val_macro_f1, _ = precision_recall_fscore_support(y_val, y_val_pred, average="macro", zero_division=0)

    # Đánh giá trên Test
    y_test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_p, test_r, test_f1, _ = precision_recall_fscore_support(y_test, y_test_pred, average="weighted", zero_division=0)
    test_macro_p, test_macro_r, test_macro_f1, _ = precision_recall_fscore_support(y_test, y_test_pred, average="macro", zero_division=0)

    # Báo cáo theo từng lớp trên tập Test
    cr_test = classification_report(y_test, y_test_pred, target_names=classes, output_dict=True, zero_division=0)

    results["models"][name] = {
        "validation": {
            "accuracy": float(val_acc),
            "weighted_precision": float(val_p),
            "weighted_recall": float(val_r),
            "weighted_f1": float(val_f1),
            "macro_precision": float(val_macro_p),
            "macro_recall": float(val_macro_r),
            "macro_f1": float(val_macro_f1)
        },
        "test": {
            "accuracy": float(test_acc),
            "weighted_precision": float(test_p),
            "weighted_recall": float(test_r),
            "weighted_f1": float(test_f1),
            "macro_precision": float(test_macro_p),
            "macro_recall": float(test_macro_r),
            "macro_f1": float(test_macro_f1),
            "class_metrics": {
                cls: {
                    "precision": float(cr_test[cls]["precision"]),
                    "recall": float(cr_test[cls]["recall"]),
                    "f1": float(cr_test[cls]["f1-score"]),
                    "support": int(cr_test[cls]["support"])
                }
                for cls in classes
            }
        }
    }

    print(f"    Val  Acc: {val_acc*100:.2f}% | Val Macro F1: {val_macro_f1*100:.2f}%")
    print(f"    Test Acc: {test_acc*100:.2f}% | Test Macro F1: {test_macro_f1*100:.2f}%")
    if "BOMBAY" in classes:
        print(f"    BOMBAY (Test): Recall={cr_test['BOMBAY']['recall']*100:.2f}%, F1={cr_test['BOMBAY']['f1-score']*100:.2f}%")

# Lưu kết quả JSON
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n[OK] Đã hoàn tất huấn luyện 4 mô hình và lưu kết quả vào: {OUT_JSON}")
