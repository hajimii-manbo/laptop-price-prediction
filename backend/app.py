# -*- coding: utf-8 -*-
"""笔记本价格预测可视化系统 - Flask 后端 API"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
FRONTEND_DIST = os.path.join(PROJECT_ROOT, "frontend", "dist")

# 注册绝对路径
sys.path.insert(0, PROJECT_ROOT)

# 模型与数据路径
FEATURE_CSV = os.path.join(PROJECT_ROOT, "output", "feature_output", "feature_data.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "output", "regression_output", "models", "xgboost_reg.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "output", "regression_output", "models", "scaler.pkl")

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")
CORS(app)

# 全局加载模型（启动时一次性加载）
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# 加载全部三个回归模型
ridge_model_path = os.path.join(PROJECT_ROOT, "output", "regression_output", "models", "ridge线性回归_reg.pkl")
rf_model_path = os.path.join(PROJECT_ROOT, "output", "regression_output", "models", "random_forest_reg.pkl")
ridge_model = joblib.load(ridge_model_path)
rf_model = joblib.load(rf_model_path)

# 加载特征数据并准备特征列名
df_all = pd.read_csv(FEATURE_CSV)
drop_cols = ["Price", "target_Price", "Brand", "CPU", "GPU", "RAM", "Storage", "OS",
             "TypeName", "ScreenResolution", "Weight", "Unnamed: 0"]
feature_cols = df_all.drop([c for c in drop_cols if c in df_all.columns], axis=1).columns.tolist()
all_feature_names = feature_cols

# ==================== 预计算：测试集划分与三模型预测 ====================
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X_full = df_all.drop([c for c in drop_cols if c in df_all.columns], axis=1)
y_full = df_all["Price"]
X_train, X_test, y_train, y_test = train_test_split(X_full, y_full, test_size=0.2, random_state=42)
X_test_sc = scaler.transform(X_test)
X_train_sc = scaler.transform(X_train)

# 三模型预测
y_pred_xgb = model.predict(X_test_sc)
y_pred_ridge = ridge_model.predict(X_test_sc)
y_pred_rf = rf_model.predict(X_test_sc)

# ==================== 预计算：5折交叉验证（启动时运行一次） ====================
# 修复 sklearn 版本兼容性（模型用 1.3.0 训练，当前环境为更高版本）
for mdl in [ridge_model, rf_model]:
    for attr in ["monotonic_cst"]:
        if not hasattr(mdl, attr):
            setattr(mdl, attr, None)

cv_models = {
    "Ridge线性回归": ridge_model,
    "随机森林回归": rf_model,
    "XGBoost回归": model,
}
cv_results_cached = []
for name, mdl in cv_models.items():
    # MAE 需要 neg_mean_absolute_error
    mae_scores = cross_val_score(mdl, X_train_sc, y_train, cv=5,
                                 scoring="neg_mean_absolute_error")
    r2_scores = cross_val_score(mdl, X_train_sc, y_train, cv=5, scoring="r2")
    cv_results_cached.append({
        "name": name,
        "mae_mean": round(float(-mae_scores.mean()), 3),
        "mae_std": round(float(mae_scores.std()), 3),
        "r2_mean": round(float(r2_scores.mean()), 4),
        "r2_std": round(float(r2_scores.std()), 4),
    })


# ==================== 静态文件服务 ====================

@app.route("/")
def serve_index():
    return send_from_directory(FRONTEND_DIST, "index.html")


@app.route("/assets/<path:filename>")
def serve_assets(filename):
    return send_from_directory(os.path.join(FRONTEND_DIST, "assets"), filename)


# ==================== 数据接口 ====================

@app.route("/api/data/overview")
def data_overview():
    """数据概览统计（从实际数据动态计算）"""
    # 计算 best_model_r2
    best_r2 = r2_score(y_test, y_pred_xgb)

    return jsonify({
        "total_samples": len(df_all),
        "total_features": len(feature_cols),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "price_min": round(float(df_all["Price"].min()), 2),
        "price_max": round(float(df_all["Price"].max()), 2),
        "price_mean": round(float(df_all["Price"].mean()), 2),
        "price_median": round(float(df_all["Price"].median()), 2),
        "brands_count": int(df_all["Brand"].nunique()),
        "best_model_r2": round(float(best_r2), 4)
    })


@app.route("/api/data/metrics")
def data_metrics():
    """三模型评估指标（动态评估）"""
    def calc_metrics(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        return {
            "mae": round(float(mae), 3),
            "mse": round(float(mse), 3),
            "rmse": round(float(rmse), 3),
            "r2": round(float(r2), 4)
        }

    return jsonify({
        "models": [
            {"name": "Ridge线性回归", **calc_metrics(y_test, y_pred_ridge)},
            {"name": "随机森林回归", **calc_metrics(y_test, y_pred_rf)},
            {"name": "XGBoost回归", **calc_metrics(y_test, y_pred_xgb)}
        ]
    })


@app.route("/api/data/cross_validation")
def data_cross_validation():
    """5折交叉验证结果（启动时已预计算）"""
    return jsonify({"models": cv_results_cached})


@app.route("/api/data/feature_importance")
def data_feature_importance():
    """XGBoost 特征重要性 Top8（从模型动态提取）"""
    # 从实际训练的 XGBoost 模型获取特征重要性
    raw_importances = model.feature_importances_
    # 找到所有特征中非零重要性对应的列名
    paired = []
    for name, imp in zip(all_feature_names, raw_importances):
        paired.append({"name": name, "importance": float(imp)})
    # 按重要性降序排列，取 Top8
    paired.sort(key=lambda x: x["importance"], reverse=True)
    top8 = paired[:8]
    return jsonify({"features": top8})


@app.route("/api/data/charts/price_distribution")
def chart_price_distribution():
    """价格分布直方图数据"""
    prices = df_all["Price"].dropna().values.tolist()
    return jsonify({"prices": prices})


@app.route("/api/data/charts/brand_boxplot")
def chart_brand_boxplot():
    """品牌价格箱线图数据"""
    brands = df_all["Brand"].unique().tolist()
    data = []
    for brand in brands:
        brand_prices = df_all[df_all["Brand"] == brand]["Price"].dropna().values.tolist()
        data.append({"brand": brand, "prices": brand_prices})
    return jsonify({"brands": data})


@app.route("/api/data/charts/correlation")
def chart_correlation():
    """核心配置相关性矩阵"""
    cols = ["Price", "RAM_GB", "Storage_GB", "CPU_rank", "GPU_rank", "ScreenSize", "Weight_kg"]
    corr_df = df_all[cols].corr()
    result = {
        "labels": cols,
        "matrix": corr_df.values.tolist()
    }
    return jsonify(result)


@app.route("/api/data/charts/ram_scatter")
def chart_ram_scatter():
    """RAM vs 价格散点图数据"""
    sample_n = min(500, len(df_all))
    data = df_all[["RAM_GB", "Price"]].dropna().sample(sample_n, random_state=42).values.tolist()
    return jsonify({"data": data})


@app.route("/api/data/charts/true_vs_pred")
def chart_true_vs_pred():
    """真实值 vs 预测值散点图（测试集，复用预计算结果）"""
    points = []
    for true_val, pred_val in zip(y_test.values, y_pred_xgb):
        points.append([float(true_val), float(pred_val)])
    return jsonify({"points": points, "min_price": float(y_test.min()), "max_price": float(y_test.max())})


@app.route("/api/data/charts/residuals")
def chart_residuals():
    """残差分布数据（复用预计算结果）"""
    residuals = (y_test.values - y_pred_xgb).tolist()
    return jsonify({"residuals": residuals})


# ==================== 预测接口 ====================

@app.route("/api/predict", methods=["POST"])
def predict():
    """笔记本价格预测"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "error": "请求体为空"}), 400

        # 构建全零特征向量
        input_vector = {col: 0.0 for col in all_feature_names}

        # 填入核心特征
        input_vector["CPU_rank"] = float(data.get("cpu_rank", 2))
        input_vector["GPU_rank"] = float(data.get("gpu_rank", 1))
        input_vector["RAM_GB"] = float(data.get("ram_gb", 8))
        input_vector["Storage_GB"] = float(data.get("storage_gb", 256))
        input_vector["ScreenSize"] = float(data.get("screen_size", 15.6))
        input_vector["Weight_kg"] = float(data.get("weight_kg", 1.8))

        # Screen_category 分箱
        screen_size = float(data.get("screen_size", 15.6))
        if screen_size <= 14:
            input_vector["Screen_category"] = 0
        elif screen_size <= 16:
            input_vector["Screen_category"] = 1
        else:
            input_vector["Screen_category"] = 2

        # 高端品牌标记
        premium_brands = ["Apple", "Dell", "HP", "Lenovo", "Asus"]
        brand = data.get("brand", "Dell")
        input_vector["is_premium_brand"] = 1 if brand in premium_brands else 0

        # Label编码
        input_vector["CPU_rank_code"] = input_vector["CPU_rank"]
        input_vector["GPU_rank_code"] = input_vector["GPU_rank"]
        input_vector["Screen_category_code"] = input_vector["Screen_category"]
        input_vector["is_premium_brand_code"] = input_vector["is_premium_brand"]

        # 默认值
        input_vector["Price_is_outlier"] = 0.0
        input_vector["target_Price"] = 0.0

        # 品牌 OneHot
        brand_col = f"Brand_{brand}"
        if brand_col in input_vector:
            input_vector[brand_col] = 1.0

        # OS OneHot
        os_input = data.get("os", "Windows 10")
        os_col_map = {
            "Windows": "OS_Windows 10",
            "Windows 10": "OS_Windows 10",
            "Windows 7": "OS_Windows 7",
            "Windows 10 S": "OS_Windows 10 S",
            "macOS": "OS_macOS",
            "Mac OS X": "OS_Mac OS X",
            "Linux": "OS_Linux",
            "Chrome OS": "OS_Chrome OS",
            "No OS": "OS_No OS"
        }
        os_col = os_col_map.get(os_input, "OS_Windows 10")
        if os_col in input_vector:
            input_vector[os_col] = 1.0

        # 构造 DataFrame 并使用 scaler 标准化
        input_df = pd.DataFrame([input_vector])
        input_features = input_df[feature_cols]
        input_scaled = scaler.transform(input_features)

        # 预测
        pred_price = model.predict(input_scaled)[0]
        pred_price = max(0, round(float(pred_price), 2))

        return jsonify({
            "success": True,
            "predicted_price": pred_price,
            "currency": "EUR"
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/data/feature_options")
def feature_options():
    """返回预测表单可选项"""
    return jsonify({
        "cpu_options": [
            {"value": 1, "label": "入门级 (i3 / Ryzen 3)"},
            {"value": 2, "label": "中级 (i5 / Ryzen 5)"},
            {"value": 3, "label": "高级 (i7 / Ryzen 7)"},
            {"value": 4, "label": "旗舰级 (i9 / Ryzen 9)"}
        ],
        "gpu_options": [
            {"value": 0, "label": "集成显卡"},
            {"value": 1, "label": "入门独显 (MX / Vega)"},
            {"value": 2, "label": "中级独显 (GTX / RX)"},
            {"value": 3, "label": "高端独显 (RTX)"}
        ],
        "brand_options": [
            "Apple", "Dell", "HP", "Lenovo", "Asus", "Acer", "MSI",
            "Razer", "Samsung", "LG", "Google", "Microsoft", "Huawei",
            "Xiaomi", "Toshiba", "Fujitsu", "Chuwi", "Mediacom", "Vero"
        ],
        "os_options": [
            "Windows 10", "Windows 7", "Windows 10 S",
            "macOS", "Mac OS X", "Linux", "Chrome OS", "No OS"
        ]
    })


if __name__ == "__main__":
    print("=" * 50)
    print("笔记本价格预测 API 服务启动中...")
    print(f"模型路径: {MODEL_PATH}")
    print(f"特征数据: {FEATURE_CSV}")
    print(f"前端静态文件: {FRONTEND_DIST}")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)