#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标准清洗流程，适配笔记本数据集
流程：原始备份→去重→分层缺失填充→异常值处理→数据校验→清洗报告
"""
import pandas as pd
import numpy as np
import os
import sys
import io

# 中文乱码修复
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "laptop_data.csv")
CLEAN_OUTPUT_DIR = os.path.join(BASE_DIR, "output", "clean_output")
os.makedirs(CLEAN_OUTPUT_DIR, exist_ok=True)

# 1. 读取原始数据+备份
print("="*80)
print("第一部分：数据加载与原始备份")
print("="*80)
raw_df = pd.read_csv(RAW_DATA_PATH)
print(f"原始数据尺寸：{raw_df.shape}")

# 原始数据备份
backup_path = os.path.join(CLEAN_OUTPUT_DIR, "original_laptop_backup.csv")
raw_df.to_csv(backup_path, index=False, encoding="utf-8")
print(f"[OK] 原始数据备份完成：{backup_path}")
clean_df = raw_df.copy()

# 2. 数据去重（双维度去重）
print("\n" + "="*80)
print("第二部分：数据去重")
print("="*80)
def remove_duplicates(df):
    # 1 完全重复行删除
    dup_all = df.duplicated().sum()
    if dup_all > 0:
        print(f"[警告] 完全重复行 {dup_all} 条，已删除")
        df = df.drop_duplicates(keep="first")
    else:
        print("[OK] 无全局重复行")
    # 2 主键去重（笔记本型号+品牌唯一标识）
    if "Model" in df.columns and "Brand" in df.columns:
        dup_key = df.duplicated(subset=["Brand", "Model"]).sum()
        if dup_key > 0:
            print(f"[警告] 品牌+型号重复 {dup_key} 条，已删除")
            df = df.drop_duplicates(subset=["Brand", "Model"], keep="first")
        else:
            print("[OK] 无品牌+型号重复")
    return df, dup_all

clean_df, total_dup = remove_duplicates(clean_df)
print(f"去重后数据行数：{len(clean_df)}")

# 3. 缺失值填充（分类型/数值型分层策略）
print("\n" + "="*80)
print("第三部分：缺失值填充")
print("="*80)
def fill_missing(df):
    miss_total = df.isnull().sum().sum()
    miss_cols = df.isnull().sum()[df.isnull().sum() > 0]
    print(f"原始缺失总数量：{miss_total}，含缺失字段：{len(miss_cols)}")
    fill_log = {}
    # 数值列：价格、内存、硬盘、屏幕尺寸等
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        cnt = df[col].isnull().sum()
        if cnt == 0:
            continue
        ratio = cnt / len(df) * 100
        if ratio < 5:
            val = df[col].median()
            df[col].fillna(val, inplace=True)
            fill_log[col] = f"中位数填充 {val:.2f}"
        elif ratio < 30:
            val = df[col].mean()
            df[col].fillna(val, inplace=True)
            fill_log[col] = f"均值填充 {val:.2f}"
        else:
            df[col].fillna(-1, inplace=True)
            fill_log[col] = "高缺失标记-1"
    # 分类列：品牌、CPU、GPU、操作系统等
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        cnt = df[col].isnull().sum()
        if cnt == 0:
            continue
        ratio = cnt / len(df) * 100
        mode_val = df[col].mode()[0] if not df[col].mode().empty else "未知"
        if ratio < 5:
            df[col].fillna(mode_val, inplace=True)
            fill_log[col] = f"众数填充 {mode_val}"
        elif ratio < 30:
            df[col].fillna("未知", inplace=True)
            fill_log[col] = "标记：未知"
        else:
            df[col].fillna("未填写", inplace=True)
            fill_log[col] = "标记：未填写"
    print("缺失填充记录：")
    for k, v in fill_log.items():
        print(f"  {k} : {v}")
    return df, fill_log

clean_df, fill_records = fill_missing(clean_df)

# 4. 异常值处理（三类方法：业务截断/IQR标记）
print("\n" + "="*80)
print("第四部分：异常值处理")
print("="*80)
def handle_outlier(df):
    log = {}
    # 1 业务截断：价格、内存、硬盘不能小于0
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        invalid = ((df[col] < 0)).sum()
        if invalid > 0:
            df[col] = df[col].clip(lower=0.01)
            log[col] = f"截断负数异常，共{invalid}条"
            print(f"  {col} 负数异常 {invalid} 个已修正")
    # 2 IQR通用数值异常标记（价格核心目标）
    if "Price" in df.columns:
        Q1 = df["Price"].quantile(0.25)
        Q3 = df["Price"].quantile(0.75)
        IQR = Q3 - Q1
        low = Q1 - 1.5 * IQR
        high = Q3 + 1.5 * IQR
        out_num = ((df["Price"] < low) | (df["Price"] > high)).sum()
        if 0 < out_num < len(df)*0.1:
            df["Price_is_outlier"] = ((df["Price"]<low)|(df["Price"]>high)).astype(int)
            log["Price"] = f"IQR标记异常{out_num}个"
            print(f"  Price 标记异常字段，共{out_num}个极端价格")
    return df, log

clean_df, outlier_records = handle_outlier(clean_df)

# 5. 清洗后全量校验（标准化校验逻辑）
print("\n" + "="*80)
print("第五部分：清洗完整性校验")
print("="*80)
def validate_data(raw_df, clean_df):
    res = {}
    # 缺失校验
    res["miss_total"] = clean_df.isnull().sum().sum()
    # 重复校验
    res["dup_total"] = clean_df.duplicated().sum()
    if "Brand" in clean_df.columns and "Model" in clean_df.columns:
        res["dup_key"] = clean_df.duplicated(subset=["Brand", "Model"]).sum()
    else:
        res["dup_key"] = 0
    # 价格负数校验
    if "Price" in clean_df.columns:
        res["negative_price"] = (clean_df["Price"] < 0).sum()
    else:
        res["negative_price"] = 0
    print(f"剩余缺失值：{res['miss_total']}")
    print(f"剩余全局重复：{res['dup_total']}")
    print(f"剩余品牌+型号重复：{res['dup_key']}")
    print(f"负价格数量：{res['negative_price']}")
    return res

validation = validate_data(raw_df, clean_df)

# 6. 生成标准清洗报告
print("\n" + "="*80)
print("第六部分：生成标准化清洗报告")
print("="*80)
def gen_report(raw, clean, fill_log, out_log, val, out_dir):
    rep_path = os.path.join(out_dir, "laptop_clean_report.txt")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("========== 笔记本数据集清洗报告==========\n")
        f.write(f"原始样本：{len(raw)} | 清洗样本：{len(clean)}\n")
        f.write(f"原始字段：{len(raw.columns)} | 清洗字段：{len(clean.columns)}\n\n")
        f.write("1.去重记录\n")
        f.write(f"全局重复行数：{total_dup}，清洗后重复：{val['dup_total']}\n")
        f.write(f"品牌+型号重复：{val['dup_key']}\n\n")
        f.write("2.缺失值处理明细\n")
        for k, v in fill_log.items():
            f.write(f"  {k} : {v}\n")
        f.write("\n3.异常值处理明细\n")
        for k, v in out_log.items():
            f.write(f"  {k} : {v}\n")
        f.write("\n4.校验结果\n")
        f.write(f"缺失值校验：{'通过' if val['miss_total']==0 else '异常'}\n")
        f.write(f"重复值校验：{'通过' if val['dup_total']==0 and val['dup_key']==0 else '异常'}\n")
        f.write(f"价格无负数：{'通过' if val['negative_price']==0 else '异常'}\n\n")
        f.write("5.清洗总结\n")
        f.write("处理手段：备份→去重→分层缺失填充→价格截断→IQR异常标记→数据校验\n")
        f.write(f"报告生成时间：{pd.Timestamp.now()}\n")
    return rep_path

report_file = gen_report(raw_df, clean_df, fill_records, outlier_records, validation, CLEAN_OUTPUT_DIR)
# 保存清洗后数据
clean_save = os.path.join(CLEAN_OUTPUT_DIR, "cleaned_laptop.csv")
clean_df.to_csv(clean_save, index=False, encoding="utf-8")
print(f"[OK] 清洗数据保存：{clean_save}")
print(f"[OK] 清洗报告保存：{report_file}")

print("\n==== 笔记本数据清洗全流程执行完毕 ====")
print("输出文件清单：")
print(f"1 原始备份：{backup_path}")
print(f"2 清洗后数据：{clean_save}")
print(f"3 清洗报告：{report_file}")