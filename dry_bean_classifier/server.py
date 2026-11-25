"""
FastAPI backend cho hệ thống phân loại giống đậu khô (Dry Bean).
Phát triển từ mô hình huấn luyện ở Giai đoạn 1 (Accuracy Test = 92.32%).

Cách khởi động:
    uvicorn server:app --reload --host 127.0.0.1 --port 8000

Trang web: http://127.0.0.1:8000
"""
from __future__ import annotations

import os
import json
import joblib
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd

# ---------------------------------------------------------------------------
# Cấu hình đường dẫn
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_CSV  = Path("E:/học Máy/dry_bean_classifier/data_clean.csv")

app = FastAPI(title="Dry Bean Classifier API")

# Gồm model, scaler, tên lớp và danh sách đặc trưng (được nạp khi khởi động)
model = None
scaler = None
class_names: list[str] = []
feature_names: list[str] = []
models: dict[str, object] = {}


def load_artifacts():
    global model, scaler, class_names, feature_names, models
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    class_names = joblib.load(MODELS_DIR / "class_names.pkl")
    feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")
    print(f"[OK] Đã nạp mô hình: {type(model).__name__}")
    print(f"[OK] Số đặc trưng: {len(feature_names)}")

    # Nạp TOÀN BỘ model đã huấn luyện (để lựa chọn model khi predict)
    models = {}
    for name in ["RandomForest", "LogisticRegression", "SVM", "MLP"]:
        p = MODELS_DIR / f"{name}.joblib"
        if p.exists():
            models[name] = joblib.load(p)
            print(f"[OK] Đã nạp model: {name}")
    print(f"[OK] Tổng số model sẵn sàng: {len(models)}")


load_artifacts()


# ---------------------------------------------------------------------------
# Danh sách các trường nhập (phải khớp 1:1 với feature_names trong mô hình)
# ---------------------------------------------------------------------------
FEATURES = {
    "Area": "Diện tích (Area)",
    "Perimeter": "Chu vi (Perimeter)",
    "MajorAxisLength": "Độ dài trục chính (MajorAxisLength)",
    "MinorAxisLength": "Độ dài trục phụ (MinorAxisLength)",
    "AspectRation": "Tỷ lệAspect (AspectRation)",
    "Eccentricity": "Eccentricity",
    "ConvexArea": "Diện tích bao lồi (ConvexArea)",
    "EquivDiameter": "Đường kính tương đương (EquivDiameter)",
    "Extent": "Extent",
    "Solidity": "Solidity",
    "roundness": "Độ tròn (Roundness)",
    "Compactness": "Compactness",
    "ShapeFactor1": "ShapeFactor1",
    "ShapeFactor2": "ShapeFactor2",
    "ShapeFactor3": "ShapeFactor3",
    "ShapeFactor4": "ShapeFactor4",
}

# Sắp xếp theo đúng thứ tự feature_names để tránh sai khớp
FEATURE_KEYS = list(feature_names)


class InputFeatures(BaseModel):
    """Dữ liệu đầu vào từ frontend (16 đặc trưng hình thái)."""
    model_config = {"extra": "forbid"}

    Area: float
    Perimeter: float
    MajorAxisLength: float
    MinorAxisLength: float
    AspectRation: float
    Eccentricity: float
    ConvexArea: float
    EquivDiameter: float
    Extent: float
    Solidity: float
    roundness: float
    Compactness: float
    ShapeFactor1: float
    ShapeFactor2: float
    ShapeFactor3: float
    ShapeFactor4: float

    def to_array(self) -> list[float]:
        return [float(getattr(self, k)) for k in FEATURE_KEYS]


# ---------------------------------------------------------------------------
# Trang chủ
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse((BASE_DIR / "static" / "index.html").read_text(encoding="utf-8"))


# Gắn thư mục tĩnh (CSS/JS nếu cần)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


# ---------------------------------------------------------------------------
# Endpoints dự đoán
# ---------------------------------------------------------------------------
# Dùng dict-based input thay vì Pydantic model để tránh lỗi field definition
@app.post("/api/predict")
async def predict(request: Request):
    print("[DEBUG] /api/predict called")
    try:
        data = await request.json()
        print("[DEBUG] request.json() ->", data)

        # Kiểm tra và lấy giá trị 16 đặc trưng
        features = {}
        for k in FEATURE_KEYS:
            if k not in data:
                return JSONResponse(
                    {"success": False, "error": f"Thiếu trường: {k}"},
                    status_code=400
                )
            features[k] = float(data[k])

        # Chuẩn hóa và dự đoán (có thể chọn model)
        model_name = data.get("model", "MLP")
        selected = models.get(model_name, model)
        x = scaler.transform(pd.DataFrame([features], columns=FEATURE_KEYS))
        probs = selected.predict_proba(x)[0]
        pred_idx = int(selected.predict(x)[0])
        pred_class = class_names[pred_idx]
        conf = float(probs[pred_idx])

        return JSONResponse({
            "success": True,
            "predicted_class": pred_class,
            "model_used": model_name,
            "confidence": round(conf, 4),
            "confidence_percent": round(conf * 100, 2),
            "probabilities": {
                cls: round(float(p) * 100, 2) for cls, p in zip(class_names, probs)
            },
        })
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=400)


@app.get("/api/beans")
async def bean_list():
    """Trả về danh sách 7 giống đậu (dùng cho dropdown/placeholder)."""
    return JSONResponse({"beans": class_names})


@app.get("/api/stats")
async def stats():
    """Trả về thống kê dataset (Dashboard)."""
    p = MODELS_DIR / "dataset_stats.json"
    if p.exists():
        return JSONResponse(json.loads(p.read_text(encoding="utf-8")))
    return JSONResponse({"error": "Chưa có dữ liệu thống kê"}, status_code=404)


@app.get("/api/models")
async def model_list():
    """Trả về bảng so sánh các mô hình (validation + test)."""
    p = MODELS_DIR / "model_comparison.json"
    if p.exists():
        return JSONResponse(json.loads(p.read_text(encoding="utf-8")))
    return JSONResponse({"error": "Chưa có dữ liệu so sánh"}, status_code=404)


@app.post("/api/compare")
async def compare(request: Request):
    """Chạy dự đoán bằng TẤT CẢ model, trả về kết quả cạnh nhau."""
    try:
        data = await request.json()
        features = {}
        for k in FEATURE_KEYS:
            if k not in data:
                return JSONResponse(
                    {"success": False, "error": f"Thiếu trường: {k}"},
                    status_code=400
                )
            features[k] = float(data[k])

        x = scaler.transform(pd.DataFrame([features], columns=FEATURE_KEYS))
        results = {}
        for name, m in models.items():
            probs = m.predict_proba(x)[0]
            pred_idx = int(m.predict(x)[0])
            pred_class = class_names[pred_idx]
            conf = float(probs[pred_idx])
            results[name] = {
                "predicted_class": pred_class,
                "confidence_percent": round(conf * 100, 2),
                "probabilities": {
                    cls: round(float(p) * 100, 2) for cls, p in zip(class_names, probs)
                },
            }
        return JSONResponse({"success": True, "results": results})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=400)
