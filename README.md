# 笔记本电脑规格与价格预测

> 贵州中医药大学 · 第十三组 · 团队答辩项目

基于机器学习的笔记本电脑价格预测与可视化分析系统。项目覆盖「数据探查 → 清洗 → 特征工程 → 回归建模 → 模型评估 → Web 可视化与在线预测」完整链路，对比 Ridge 线性回归、随机森林、XGBoost 三种回归模型，并以 Flask + React 提供可视化看板与实时价格预测接口。

## 项目亮点

- **全流程数据科学管线**：5 个 Python 脚本按序执行，每步自动生成报告与图表，过程可复现。
- **多模型对比评估**：测试集 + 5 折交叉验证双重评估，最优模型 XGBoost 达到 **R² = 0.8522、MAE ≈ 110.18 EUR**。
- **前后端一体化**：Flask 后端动态计算指标并托管前端构建产物，一个端口即可访问完整系统。
- **交互式可视化**：ECharts 呈现价格分布、品牌箱线图、相关性热力图、特征重要性、真实值-预测值散点、残差分布等。

## 技术栈

| 层级 | 技术 |
|---|---|
| 数据分析 | Python 3、pandas、numpy、matplotlib、seaborn、scipy |
| 机器学习 | scikit-learn、XGBoost、joblib |
| 后端 API | Flask 3、flask-cors |
| 前端 | React 18、TypeScript 5、Vite 5、TailwindCSS 3、ECharts 5 |

## 目录结构

```
.
├── data_exploration.py        # ① 数据探查：字段类型、缺失、分布
├── data_cleaning.py           # ② 数据清洗：备份→去重→缺失填充→异常处理→校验
├── eda_feature.py             # ③ EDA 与特征工程：特征构造、选择、标准化
├── regression.py              # ④ 回归建模：训练、交叉验证、评估、可视化、保存模型
├── predict_laptop_price.py    # ⑤ 独立推理脚本：输入配置字典输出预测价格
├── data/
│   └── laptop_data.csv        # 原始数据集（1303 行 × 12 列）
├── output/
│   ├── shared/                # 数据探查报告
│   ├── clean_output/          # 清洗报告、清洗后数据、原始备份
│   ├── feature_output/        # 特征数据、EDA 报告与图表
│   └── regression_output/     # 模型文件(.pkl)、评估报告、可视化图表
├── backend/
│   ├── app.py                 # Flask API 服务（兼托管前端静态文件）
│   └── requirements.txt       # 后端 Python 依赖
├── frontend/
│   ├── src/                   # React 源码（页面组件、图表 Hook）
│   ├── dist/                  # 生产构建产物
│   └── package.json           # 前端依赖与脚本
└── .trae/documents/           # 项目 PRD 与技术架构文档
```

## 数据集说明

原始数据共 **1303 条**笔记本记录、**12 个字段**：Company、TypeName、Inches、ScreenResolution、Cpu、Ram、Memory、Gpu、OpSys、Weight、Price（单位：EUR）等。

清洗与特征工程要点：

- 双维度去重（全局重复行、品牌+型号），本项目数据无重复；
- 分层缺失值填充、价格截断，IQR 标记异常值 29 条；
- 构造 `CPU_rank`（1-4 档）、`GPU_rank`（0-3 档）、`Screen_category`、`is_premium_brand`、品牌/系统 OneHot 等特征；
- 最终形成 **39 维特征**，按 8:2 划分训练集（1042 条）与测试集（261 条）。

## 模型结果

测试集评估（按 8:2 划分，`random_state=42`）：

| 模型 | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge 线性回归 | 150.86 | 221.50 | 0.7471 |
| 随机森林回归 | 122.36 | 185.50 | 0.8227 |
| **XGBoost 回归（最优）** | **110.18** | **169.34** | **0.8522** |

5 折交叉验证（均值 ± 标准差）：XGBoost R² = 0.8200 ± 0.0242，性能最稳定。

核心结论：**CPU/GPU 性能等级是价格的头号驱动因子**，内存/硬盘容量与之显著正相关，品牌溢价与屏幕尺寸也有明显影响。

## 快速开始

### 1. 复现分析管线（可选）

仓库已包含全部中间产物与训练好的模型，直接跳到第 2 步即可运行系统；如需从零复现：

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn==1.3.2 xgboost joblib

python data_exploration.py    # ① 数据探查
python data_cleaning.py       # ② 数据清洗
python eda_feature.py         # ③ 特征工程与 EDA
python regression.py          # ④ 训练并保存三个模型
```

### 2. 启动后端

```bash
cd backend
pip install -r requirements.txt
python app.py
```

服务运行在 `http://localhost:5000`，同时托管前端构建产物，浏览器直接访问即可看到完整看板。

### 3. 前端开发模式（可选）

```bash
cd frontend
npm install
npm run dev        # http://localhost:3000，已配置 /api 代理到 5000
npm run build      # 产物输出到 frontend/dist，供后端托管
```

### 4. 在线预测 API

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"brand":"Dell","cpu_rank":3,"gpu_rank":3,"ram_gb":16,"storage_gb":512,"screen_size":15.6,"weight_kg":2.0,"os":"Windows 10"}'
```

返回：`{"success": true, "predicted_price": 1234.56, "currency": "EUR"}`

其他数据接口：

| 接口 | 说明 |
|---|---|
| `GET /api/data/overview` | 数据与训练概览统计 |
| `GET /api/data/metrics` | 三模型测试集指标 |
| `GET /api/data/cross_validation` | 5 折交叉验证结果 |
| `GET /api/data/feature_importance` | XGBoost 特征重要性 Top8 |
| `GET /api/data/charts/*` | 各图表数据（分布/箱线/相关性/散点/残差） |
| `GET /api/data/feature_options` | 预测表单可选项 |

### 5. 脚本方式单条预测

```bash
python predict_laptop_price.py   # 内置示例配置，直接运行查看预测结果
```

## 注意事项

- `frontend/node_modules` 未纳入版本管理，克隆后执行 `npm install` 恢复；
- 预测价格单位为 **EUR**（数据集为欧洲市场笔记本数据）；
- 模型于 scikit-learn 1.3.x 训练，后端已处理高版本 sklearn 的字段兼容；
- 图表脚本依赖中文字体（SimHei / Microsoft YaHei），Linux 环境运行需自行安装。

## 团队

贵州中医药大学 · 第十三组（团队答辩项目）
