import pandas as pd
import os

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "laptop_data.csv")

# 读取数据
df = pd.read_csv(DATA_PATH)

print("="*60)
print("笔记本数据集基础探查结果")
print("="*60)
print(f"数据集总行数：{len(df)}，总列数：{len(df.columns)}")
print("\n字段列表：")
for idx, col in enumerate(df.columns):
    print(f"{idx+1}. {col}")

print("\n前5行数据预览：")
print(df.head())

try:
    print("\n数据类型：")
    print(df.dtypes)

    print("\n缺失值统计：")
    print(df.isnull().sum())

    print("\n数值型字段描述性统计：")
    print(df.describe())
except Exception as e:
    print(f"数据探查错误：{e}")
    # 若数据探查失败，返回空DataFrame
    df = pd.DataFrame()

# 保存探查结果
os.makedirs(os.path.join(BASE_DIR, "output", "shared"), exist_ok=True)
with open(os.path.join(BASE_DIR, "output", "shared", "data_exploration_report.txt"), "w", encoding="utf-8") as f:
    f.write("="*60+"\n")
    f.write("笔记本数据集探查报告\n")
    f.write("="*60+"\n")
    f.write(f"总行数：{len(df)}，总列数：{len(df.columns)}\n")
    f.write("\n字段列表：\n")
    for idx, col in enumerate(df.columns):
        f.write(f"{idx+1}. {col}\n")
    try:
        f.write("\n数据类型：\n")
        f.write(df.dtypes.to_string())
        f.write("\n前5行数据预览：\n")
        f.write(df.head().to_string())
        f.write("\n缺失值统计：\n")
        f.write(df.isnull().sum().to_string())
        f.write("\n数值型字段统计：\n")
        f.write(df.describe().to_string())
    except Exception as e:
        f.write(f"\n数据探查错误：{e}\n")

print("\n探查报告已保存至：output/shared/data_exploration_report.txt")