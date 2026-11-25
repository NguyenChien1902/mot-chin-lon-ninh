"""
Dry Bean Dataset - Data Preprocessing & Model Training
=====================================================================
Giai đoạn 1: Tiền xử lý dữ liệu + Huấn luyện / Tối ưu mô hình
Đạt Accuracy > 90% (bài toán phân loại đa lớp 7 giống đậu khô).

Các bước thực hiện:
  1. Load dữ liệu (ARFF -> DataFrame)
  2. Kiểm tra: missing, duplicate, class imbalance, thống kê
  3. Xóa duplicate, chia Train/Validation/Test (70/15/15) - stratified
  4. Feature Scaling (StandardScaler - fit trên TRAIN chỉ)
  5. Xử lý mất cân bằng: class_weight='balanced' + SMOTE (nếu cần)
  6. Huấn luyện & so sánh nhiều mô hình (Random Forest, Logistic, SVM, MLP)
  7. Đánh giá trên Validation + Test (Accuracy, Precision, Recall, F1, Confusion Matrix)
  8. Export mô hình đã chọn: model .joblib + scaler + feature_names + class_names

Đầu ra:
  models/best_model.joblib    - mô hình đã Huấn luyện
  models/scaler.joblib        - scaler (vẫn cần cho predict)
  models/preprocessor.pkl     - pipeline (scaler + model) đặt tên khác nếu muốn
  models/feature_names.pkl    - danh sách cột đặc trưng
  models/class_names.pkl      - tên 7 giống đậu
  training_report.html        - bảng kết quả + confusion matrix
"""
from __future__ import annotations

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight

# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------
DATA_ARFF = "E:/Hermes/attachments/Dry_Bean_Dataset.arff"
DATA_CSV  = "E:/học Máy/dry_bean_classifier/data_clean.csv"
OUT_DIR   = "E:/học Máy/dry_bean_classifier/models"
RANDOM_STATE = 42

# 7 giống đậu (tham chiếu)
BEAN_CLASSES = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SIRA", "SEKER"]

# 16 đặc trưng hình thái (12 dimensions + 4 shape forms)
FEATURE_COLUMNS = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"
]

os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------------
# 1. Load dữ liệu
# ----------------------------------------------------------------------------
def load_arff(path: str) -> pd.DataFrame:
    """Đọc file ARFF (.arff) -> DataFrame. Giữ nguyên tên cột từ @ATTRIBUTE."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    attr_names = []
    data_start = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("@DATA"):
            data_start = i
            break
        if s.startswith("@ATTRIBUTE"):
            # @ATTRIBUTE <name> <type>
            parts = s.split(None, 2)
            if len(parts) == 3:
                attr_names.append(parts[1].strip())

    rows = []
    for ln in lines[data_start + 1:]:
        ln = ln.strip()
        if not ln:
            continue
        rows.append(ln.split(","))

    df = pd.DataFrame(rows, columns=attr_names)
    num_cols = attr_names[:-1]  # tất cả trừ Class
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    return df


def load_or_build_clean():
    if os.path.exists(DATA_CSV):
        print(f"[INFO] Đọc dữ liệu sạch từ {DATA_CSV}")
        return pd.read_csv(DATA_CSV)
    print(f"[INFO] Xử lý từ {DATA_ARFF}")
    df = load_arff(DATA_ARFF)
    return df


# ----------------------------------------------------------------------------
# 2. Khám phá & tiền xử lý sơ bộ
# ----------------------------------------------------------------------------
def explore(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("[1] KHÁM PHÁ DỮ LIỆU")
    print("=" * 60)
    print(f"Kích thước: {df.shape}")
    print(f"\n[Tên cột] ({len(df.columns)} cột):")
    for c in df.columns:
        print(f"   - {c}")

    y = df["Class"]
    print(f"\n[Số mẫu mỗi lớp (imbalance):]")
    vc = y.value_counts()
    for cls, cnt in vc.items():
        print(f"   {cls:<10} {cnt:>5}  ({cnt / len(df) * 100:.2f}%)")

    dup = df.duplicated().sum()
    print(f"\nSố bản ghi trùng lặp (full): {dup}")

    missing = df.isna().sum().sum()
    print(f"Số giá trị thiếu: {missing}")

    print(f"\n[Thống kê min/max cột số]:")
    num = df.drop(columns=["Class"])
    print(f"   min: {num.min().to_dict()}")
    print(f"   max: {num.max().to_dict()}")

    return vc


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Xóa duplicate + reset index."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\n[Xóa duplicate] {before} -> {len(df)} mẫu (còn lại {before - len(df)} dòng trùng)")
    return df


# ----------------------------------------------------------------------------
# 3. Chia Train / Validation / Test (70 / 15 / 15) - stratified
# ----------------------------------------------------------------------------
def split_data(df: pd.DataFrame, test_size=0.15, val_size=0.15, seed=RANDOM_STATE):
    """Chia 3 tập: train 70%, validation 15%, test 15% (stratified theo Class)."""
    y = df["Class"]
    X = df.drop(columns=["Class"])

    # Bước 1: train (70%) + temp (30%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size + val_size, stratify=y, random_state=seed
    )
    # Bước 2: temp -> validation (15%) + test (15%)  => temp chia 50/50
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    print("\n" + "=" * 60)
    print("[2] CHIA TẬP TRAIN / VALIDATION / TEST")
    print("=" * 60)
    print(f"   Train    : {X_train.shape}  ({len(X_train)/len(df)*100:.1f}%)")
    print(f"   Validation: {X_val.shape}  ({len(X_val)/len(df)*100:.1f}%)")
    print(f"   Test     : {X_test.shape}  ({len(X_test)/len(df)*100:.1f}%)")

    print("\n[Phân bố lớp từng tập]")
    for name, yy in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        print(f"   {name:<10}", yy.value_counts().to_dict())

    return X_train, X_val, X_test, y_train, y_val, y_test


# ----------------------------------------------------------------------------
# 4. Feature Scaling + Xử lý mất cân bằng
# ----------------------------------------------------------------------------
def scale_features(X_train, X_val, X_test):
    """StandardScaler fit chỉ trên train, transform val/test."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xv  = scaler.transform(X_val)
    Xt  = scaler.transform(X_test)
    return Xtr, Xv, Xt, scaler


def balance_weights(y_train):
    """Tính class_weight tường minh để xem imbalance policy."""
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return dict(zip(classes, weights))


# ----------------------------------------------------------------------------
# 5. Huấn luyện & so sánh mô hình
# ----------------------------------------------------------------------------
def train_and_evaluate(Xtr, y_train, Xv, y_val, X_te, y_test, label_map):
    """
    Huấn luyện n mô hình, đánh giá trên val (chọn best), kiểm tra trên test.
    """
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_split=5,
            min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "SVM": SVC(
            kernel="rbf", class_weight="balanced", probability=True,
            random_state=RANDOM_STATE
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(256, 128), activation="relu",
            alpha=1e-4, learning_rate_init=1e-3, max_iter=500,
            early_stopping=True, random_state=RANDOM_STATE
        ),
    }

    results = []
    test_results = []
    fitted = {}
    print("\n" + "=" * 60)
    print("[3] HUẤN LUYỆN & ĐÁNH GIÁ")
    print("=" * 60)

    for name, model in models.items():
        print(f"\n>>> Huấn luyện: {name} ...")
        model.fit(Xtr, y_train)
        fitted[name] = model

        # Validation
        y_val_pred = model.predict(Xv)
        acc_v = accuracy_score(y_val, y_val_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_val, y_val_pred, average="weighted", zero_division=0)
        results.append({"model": name, "val_acc": acc_v, "val_prec": p, "val_rec": r, "val_f1": f1})
        print(f"   Val Acc={acc_v:.4f} | Weighted P={p:.4f} R={r:.4f} F1={f1:.4f}")

        # Test metrics cho TẤT CẢ model (để so sánh & lựa chọn model)
        y_test_pred_m = model.predict(X_te)
        acc_t = accuracy_score(y_test, y_test_pred_m)
        pt, rt, f1t, _ = precision_recall_fscore_support(y_test, y_test_pred_m, average="weighted", zero_division=0)
        test_results.append({"model": name, "test_acc": acc_t, "test_prec": pt, "test_rec": rt, "test_f1": f1t})
        print(f"   Test Acc={acc_t:.4f} | Weighted P={pt:.4f} R={rt:.4f} F1={f1t:.4f}")

    res_df = pd.DataFrame(results).sort_values("val_acc", ascending=False)
    print("\n[Bảng xếp hạng mô hình (Validation)]")
    print(res_df.round(4).to_string(index=False))

    test_df = pd.DataFrame(test_results).sort_values("test_acc", ascending=False)
    print("\n[Bảng xếp hạng mô hình (Test)]")
    print(test_df.round(4).to_string(index=False))

    best_name = res_df.iloc[0]["model"]
    best_model = fitted[best_name]
    print(f"\n[CHỌN MÔ HÌNH TỐT NHẤT - Validation] {best_name}")

    # Đánh giá trên Test (độc lập)
    y_test_pred = best_model.predict(X_te)
    test_acc = accuracy_score(y_test, y_test_pred)
    pre, rec, f1, _ = precision_recall_fscore_support(y_test, y_test_pred, average="weighted", zero_division=0)
    # per-class
    pre_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(y_test, y_test_pred, average=None, zero_division=0)

    print("\n[Báo cáo chi tiết trên Test]")
    print(classification_report(y_test, y_test_pred, target_names=label_map, zero_division=0))

    print(f"\nKẾT QUẢ CUỐI CÙNG (Test):")
    print(f"   Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"   Weighted Precision   : {pre:.4f}")
    print(f"   Weighted Recall      : {rec:.4f}")
    print(f"   Weighted F1-score    : {f1:.4f}")

    return best_model, best_name, {
        "test_accuracy": test_acc,
        "test_precision": pre, "test_recall": rec, "test_f1": f1,
        "val_accuracy": res_df.iloc[0]["val_acc"],
        "per_class": {
            "class": label_map, "precision": pre_c, "recall": rec_c,
            "f1": f1_c, "support": sup_c
        }
    }, fitted, res_df, test_df


# ----------------------------------------------------------------------------
# 6. Export & trực quan hóa
# ----------------------------------------------------------------------------
def export_model(best_model, scaler, label_encoder, feature_names, class_names, info,
                 out_dir=OUT_DIR, fitted=None, res_df=None, test_df=None):
    """Lưu model, scaler, feature_list, class_names + TOÀN BỘ model đã huấn luyện."""
    joblib.dump(best_model, f"{out_dir}/best_model.joblib")
    joblib.dump(scaler, f"{out_dir}/scaler.joblib")
    joblib.dump(feature_names, f"{out_dir}/feature_names.pkl")
    joblib.dump(class_names, f"{out_dir}/class_names.pkl")
    joblib.dump({"label_encoder": label_encoder, "class_names": class_names}, f"{out_dir}/labels.pkl")
    joblib.dump(info, f"{out_dir}/training_info.pkl")

    # Lưu TẤT CẢ model đã huấn luyện (để lựa chọn model khi predict)
    if fitted:
        for name, m in fitted.items():
            joblib.dump(m, f"{out_dir}/{name}.joblib")

    # Lưu bảng so sánh model (validation + test) -> JSON
    if res_df is not None and test_df is not None:
        comparison = {
            "validation": res_df.to_dict(orient="records"),
            "test": test_df.to_dict(orient="records"),
        }
        with open(f"{out_dir}/model_comparison.json", "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2, ensure_ascii=False)

    print(f"\n[THAO TÁC LƯU] Đã lưu vào {out_dir}/")
    for f in os.listdir(out_dir):
        print(f"   - {f}")

    return out_dir


def plot_confusion_matrix(y_true, y_pred, display_labels, out_path, title="Confusion Matrix (Test)"):
    """y_true/y_pred are integer-encoded; display_labels is the string list for readability."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(display_labels))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[SAVE] Confusion matrix -> {out_path}")


# ----------------------------------------------------------------------------
# 7. Chạy tổng hợp
# ----------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("          DRY BEAN CLASSIFICATION - GIAI ĐOẠN 1")
    print("  Tiền xử lý + Huấn luyện & Tối ưu mô hình (Accuracy > 90%)")
    print("=" * 60)

    df = load_or_build_clean()
    explore(df)
    df = clean(df)

    # --- Lưu thống kê dataset (cho Dashboard) ---
    class_dist = {str(k): int(v) for k, v in df["Class"].value_counts().items()}
    feature_stats = {}
    for c in FEATURE_COLUMNS:
        feature_stats[c] = {
            "min": float(df[c].min()),
            "max": float(df[c].max()),
            "mean": float(df[c].mean()),
        }
    dataset_stats = {
        "total_samples": int(len(df)),
        "num_features": len(FEATURE_COLUMNS),
        "num_classes": int(df["Class"].nunique()),
        "class_distribution": class_dist,
        "feature_stats": feature_stats,
    }
    with open(f"{OUT_DIR}/dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(dataset_stats, f, indent=2, ensure_ascii=False)
    print(f"[STATS] Đã lưu thống kê dataset -> {OUT_DIR}/dataset_stats.json")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # Scaling (fit trên train)
    Xtr, Xv, Xte, scaler = scale_features(X_train, X_val, X_test)

    # Label encoder (chuẩn hóa tên lớp về INT)
    le = LabelEncoder()
    y_train_i = le.fit_transform(y_train)
    y_val_i   = le.transform(y_val)
    y_test_i  = le.transform(y_test)
    class_names = le.classes_.tolist()
    print(f"[LABEL ENCODER] {class_names}")

    # Thử nghiệm imbalance: dùng class_weight='balanced' cho RF (không cần SMOTE)
    # (SMOTE có thể thử sau, ở đây dùng class_weight vì dataset 13.5k mẫu lớn)
    print("\n[NOTE] Sử dụng class_weight='balanced' cho RandomForest (tốt với imbalance lớn).")

    # Train & evaluate
    best_model, best_name, info, fitted, res_df, test_df = train_and_evaluate(
        Xtr, y_train_i, Xv, y_val_i, Xte, y_test_i, class_names
    )

    # Export
    export_model(best_model, scaler, le, FEATURE_COLUMNS, class_names, info,
                 fitted=fitted, res_df=res_df, test_df=test_df)

    # Confusion matrix (dùng nhãn đã encode)
    y_test_pred = best_model.predict(Xte)
    plot_confusion_matrix(y_test_i, y_test_pred, class_names,
                          f"{OUT_DIR}/confusion_matrix.png", f"Confusion Matrix - {best_name}")

    print("\n" + "=" * 60)
    print("           GIAI ĐOẠN 1 HOÀN TẤT")
    print(f"           Accuracy trên Test: {info['test_accuracy']*100:.2f}%")
    print("=" * 60)

    return info


if __name__ == "__main__":
    main()
