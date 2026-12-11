# 笔记本价格预测可视化展示系统 — 技术架构文档

## 1. 架构设计

```mermaid
flowchart TD
    subgraph Frontend["前端层 - React 18 + Vite"]
        A["Dashboard页面"] --> B["ECharts图表组件"]
        A --> C["统计卡片组件"]
        A --> D["预测表单组件"]
    end
    subgraph Backend["后端层 - Flask API"]
        E["/api/predict 预测接口"] --> F["加载XGBoost模型"]
        E --> G["加载StandardScaler"]
        H["/api/data 静态数据接口"]
    end
    subgraph Data["数据层"]
        I["model .pkl 文件"]
        J["scaler .pkl 文件"]
        K["预计算JSON数据文件"]
        L["CSV原始数据"]
    end
    D -->|"POST /api/predict"| E
    A -->|"GET /api/data"| H
    B -->|"加载JSON"| K
    F --> I
    G --> J
```

## 2. 技术描述

| 层级 | 技术选型 | 说明 |
|-----|---------|------|
| 前端框架 | React 18 + TypeScript | 组件化开发，类型安全 |
| 构建工具 | Vite 5 | 快速HMR开发体验 |
| CSS框架 | TailwindCSS 3 | 原子化CSS，深色主题定制 |
| 图表库 | ECharts 5 | 高性能Canvas渲染，丰富图表类型 |
| 后端框架 | Flask + flask-cors | 轻量API服务 |
| 机器学习 | scikit-learn + xgboost + joblib | 加载现有.pkl模型 |
| 数据处理 | pandas + numpy | 数据预计算与特征构建 |

## 3. 路由定义

### 3.1 前端路由

| 路由 | 用途 |
|------|------|
| `/` | Dashboard主页，包含所有可视化模块 |

### 3.2 后端API

| 方法 | 路由 | 用途 |
|------|------|------|
| GET | `/api/data/overview` | 返回数据概览统计 |
| GET | `/api/data/metrics` | 返回三模型评估指标 |
| GET | `/api/data/cross_validation` | 返回交叉验证结果 |
| GET | `/api/data/feature_importance` | 返回特征重要性数据 |
| GET | `/api/data/charts/price_distribution` | 返回价格分布数据 |
| GET | `/api/data/charts/brand_boxplot` | 返回品牌价格箱线图数据 |
| GET | `/api/data/charts/correlation` | 返回相关性矩阵数据 |
| GET | `/api/data/charts/ram_scatter` | 返回RAM-价格散点数据 |
| GET | `/api/data/charts/true_vs_pred` | 返回真实vs预测散点数据 |
| GET | `/api/data/charts/residuals` | 返回残差分布数据 |
| POST | `/api/predict` | 接收配置参数，返回预测价格 |

## 4. API定义

### 4.1 POST /api/predict

**请求体：**
```json
{
  "cpu_rank": 2,
  "gpu_rank": 2,
  "ram_gb": 16,
  "storage_gb": 512,
  "screen_size": 15.6,
  "screen_category": 1,
  "is_premium_brand": 1,
  "brand": "Dell",
  "os": "Windows"
}
```

**响应体：**
```json
{
  "success": true,
  "predicted_price": 723.45,
  "currency": "USD"
}
```

### 4.2 GET /api/data/metrics

**响应体：**
```json
{
  "models": [
    {
      "name": "Ridge线性回归",
      "mae": 150.86,
      "mse": 49062.978,
      "rmse": 221.502,
      "r2": 0.7471
    },
    {
      "name": "随机森林回归",
      "mae": 122.361,
      "mse": 34408.284,
      "rmse": 185.495,
      "r2": 0.8227
    },
    {
      "name": "XGBoost回归",
      "mae": 110.183,
      "mse": 28676.88,
      "rmse": 169.342,
      "r2": 0.8522
    }
  ]
}
```

## 5. 项目目录结构

```
laptop_price_project/
├── frontend/                    # React前端项目
│   ├── src/
│   │   ├── components/
│   │   │   ├── Dashboard.tsx          # 主Dashboard页面
│   │   │   ├── StatsCards.tsx         # 统计卡片组件
│   │   │   ├── EDACharts.tsx          # EDA图表网格
│   │   │   ├── ModelMetrics.tsx       # 模型指标图表+表格
│   │   │   ├── ResidualPredChart.tsx  # 残差+预测散点图
│   │   │   ├── FeatureImportance.tsx  # 特征重要性图表
│   │   │   ├── PredictPanel.tsx       # 交互式预测面板
│   │   │   └── Navbar.tsx            # 顶部导航栏
│   │   ├── hooks/
│   │   │   └── useChartData.ts        # 图表数据获取Hook
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   └── index.css
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   ├── tailwind.config.js
│   └── tsconfig.json
├── backend/                     # Flask后端
│   ├── app.py                   # Flask主应用
│   ├── data_precompute.py       # 数据预计算脚本（将CSV/pkl转为JSON）
│   └── requirements.txt
├── .trae/documents/             # 项目文档
│   ├── PRD.md
│   └── TechnicalArchitecture.md
└── ... (现有项目文件保持不变)
```

## 6. 数据流

```mermaid
flowchart LR
    A["CSV原始数据"] --> B["data_precompute.py"]
    B --> C["static/*.json 预计算数据"]
    C --> D["Flask API /api/data/*"]
    D --> E["React fetch 获取数据"]
    E --> F["ECharts渲染图表"]
    G["用户输入配置"] --> H["POST /api/predict"]
    H --> I["加载 .pkl 模型"]
    I --> J["返回预测价格"]
    J --> E
```