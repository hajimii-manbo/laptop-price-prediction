#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
笔记本价格预测推理脚本
输入笔记本配置，输出预测价格
"""
import os
import joblib
import pandas as pd

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REG_OUT = os.path.join(BASE_DIR, "output", "regression_output")
MODEL_PATH = os.path.join(REG_OUT, "models", "xgboost_reg.pkl")
SCALER_PATH = os.path.join(REG_OUT, "models", "scaler.pkl")
FEATURE_OUT = os.path.join(BASE_DIR, "output", "feature_output")
FEATURE_LIST_PATH = os.path.join(FEATURE_OUT, "feature_data.csv")

# 加载模型、标准化器、特征列表
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_cols = pd.read_csv(FEATURE_LIST_PATH).drop(["Price", "target_Price", "Brand", "CPU", "GPU", "RAM", "Storage", "OS",
                 "TypeName", "ScreenResolution", "Weight", "Unnamed: 0"], axis=1).columns.tolist()

def predict_laptop_price(input_dict):
    """
    输入笔记本配置字典，返回预测价格
    """
    # 构造输入数据
    input_df = pd.DataFrame([input_dict], columns=feature_cols)
    # 标准化
    input_scaled = scaler.transform(input_df)
    # 预测
    pred_price = model.predict(input_scaled)[0]
    # 价格非负处理
    pred_price = max(0, round(pred_price, 2))
    return pred_price

if __name__ == "__main__":
    # 示例输入：15.6英寸、i5-1240P、16GB内存、512GB固态、高端品牌
    sample_input = {
        "CPU_rank": 2,
        "GPU_rank": 2,
        "RAM_GB": 16,
        "Storage_GB": 512,
        "ScreenSize": 15.6,
        "Screen_category": 1,
        "is_premium_brand": 1,
        "Brand_Dell": 1,
        "Brand_HP": 0,
        "Brand_Lenovo": 0,
        "OS_Windows": 1
    }
    # 预测
    pred_result = predict_laptop_price(sample_input)
    print(f"===== 笔记本价格预测结果 =====")
    print(f"预测价格：{pred_result} 元")