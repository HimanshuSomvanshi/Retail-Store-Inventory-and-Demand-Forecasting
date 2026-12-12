# 🛒 Retail Store Inventory & Demand Forecasting

### AI-Powered Retail Analytics, Price Intelligence & Inventory Optimization

An end-to-end retail analytics platform designed to help retailers make smarter, data-driven decisions using historical sales, pricing, and inventory data. The project combines data engineering, exploratory data analysis, machine learning, and interactive visualization to forecast demand, analyze pricing patterns, and generate actionable inventory recommendations.

> 🚧 **Project Status:** Data pipeline, forecasting models and recommendation engine complete · Streamlit dashboard in development

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Key Features](#-key-features)
- [Scope: Proposal vs. MVP](#-scope-proposal-vs-mvp)
- [Architecture](#️-architecture)
- [Technology Stack](#️-technology-stack)
- [Dataset](#-dataset)
- [Project Roadmap](#️-project-roadmap)
- [Expected Outcomes](#-expected-outcomes)
- [Modelling Approach & Results](#-modelling-approach--results)
- [Inventory & Promotion Recommendations](#-inventory--promotion-recommendations)
- [Getting Started](#-getting-started)
- [Project Structure](#️-project-structure)
- [Future Enhancements](#-future-enhancements)
- [Disclaimer](#️-disclaimer)

---

## 🎯 Overview

Retail businesses must balance product availability, pricing decisions, and customer demand while minimizing excess inventory and missed sales opportunities.

This project builds an **AI-powered decision-support platform** that transforms historical retail data into meaningful insights and practical recommendations.

The platform provides an interactive dashboard where users can explore sales trends, understand demand patterns, evaluate pricing behavior, forecast future demand, and identify potential inventory risks.

The current version works on historical data with a complete machine learning pipeline; the dashboard is built with Streamlit.

## ❗ Problem Statement

Retailers often face several interconnected challenges:

- **Demand uncertainty:** Historical sales patterns do not always translate directly into future demand.
- **Inventory imbalance:** Overstocking increases holding costs, while understocking can lead to missed sales.
- **Pricing complexity:** Understanding the relationship between product prices, discounts, and demand can be difficult.
- **Limited visibility:** Sales, inventory, and pricing information may require substantial manual analysis.
- **Decision-making challenges:** Retail teams need clear, data-driven insights rather than relying exclusively on intuition.

This project addresses these challenges by combining data analysis, forecasting models, and business-oriented recommendations in one platform.

## 🎯 Project Objectives

1. Build a reliable data preparation pipeline for historical retail data.
2. Explore sales, demand, inventory, discount, and pricing patterns.
3. Develop machine learning models to forecast future product demand.
4. Analyze price behavior and investigate potential relationships between price changes and demand.
5. Develop inventory recommendations based on forecasted demand and available inventory information.
6. Build an interactive Streamlit dashboard to present KPIs, forecasts, and recommendations.
7. Evaluate model performance using appropriate forecasting metrics.
8. Document the implementation, assumptions, limitations, and results.

## ✨ Key Features

### 📊 1. Retail Data Analytics

- Load and validate historical retail datasets.
- Handle missing values, duplicates, and inconsistent data types.
- Perform exploratory data analysis (EDA).
- Identify sales trends, seasonality, and product-level demand patterns.
- Engineer features for machine learning models.

### 📈 2. Demand Forecasting

- Establish a baseline forecasting model.
- Explore time-series and machine learning approaches, including Prophet and XGBoost where suitable.
- Forecast demand using historical sales and relevant features.
- Evaluate forecasts against actual values using metrics such as MAE, RMSE, and MAPE where appropriate.
- Compare model performance to identify a suitable approach.

### 💰 3. Price Intelligence

- Analyze historical prices, discounts, and competitor pricing when available.
- Explore relationships between pricing changes and observed demand.
- Investigate potential price sensitivity and demand elasticity.
- Identify pricing patterns that may support better business decisions.

*Note: Reliable causal conclusions about price changes and demand require appropriate data and analysis. Observed correlations alone do not establish causation.*

### 📦 4. Inventory Optimization

- Compare forecasted demand with available inventory information.
- Identify potential overstocking and stockout risks.
- Generate data-driven inventory recommendations.
- Explore reorder suggestions when the dataset contains sufficient information to support them.

### 🖥️ 5. Interactive Streamlit Dashboard

The dashboard is planned to include:

- Key retail performance indicators.
- Historical sales and demand visualizations.
- Demand forecasts and model evaluation results.
- Product pricing and discount analysis.
- Inventory risk indicators.
- Recommendation summaries to support decision-making.

*These features describe the planned scope; availability will depend on implementation progress and dataset capabilities.*

---

## 📐 Scope: Proposal vs. MVP

The team chose **Scope B ("middle")**. It keeps the proposal's promises that the data can support and replaces the price recommendation engine with promotion and discount rules.

| Proposal item | MVP decision | Status |
|---|---|---|
| Historical analytics / KPI dashboard | In scope | ✅ analytics · dashboard in progress (teammate) |
| Demand forecasting | In scope | ✅ Baselines, Ridge, XGBoost, Prophet, blend |
| Inventory recommendation engine | In scope | ✅ Settings optimized by backtest, risk flags, order quantities |
| Pricing recommendation engine | **Replaced by** promotion and discount recommendations | ✅ Model-based "what if" over promotion × discount, profit net of promotion cost |
| Price forecasting | Dropped | Price follows demand in this data (see caveat) |
| Price intelligence | Descriptive only | ✅ Promotion uplift, discount effect, elasticity |
| CSV upload of user data | In scope | ✅ `validate_upload()` ready · UI by teammate |
| AI-assisted decision support | In scope (rule-based) | ✅ Plain-language explanation for every recommendation |
| Backend: FastAPI/Flask + PostgreSQL | Dropped | Streamlit + CSV files |
| Technology-management evaluation & presentation | In scope | ⏳ planned |

**Why price recommendations were dropped:** in this synthetic dataset, price rises *with* demand within each store × product series (estimated elasticity ≈ +1.7). Price is not an independent driver here. An engine trained on it would recommend raising prices without limit.

---

## 🏗️ Architecture

The application follows a modular data and machine learning workflow.

```text
        Historical Retail Dataset
                   |
                   v
        Data Ingestion & Validation
                   |
                   v
        Data Cleaning & Preprocessing
                   |
                   v
     Exploratory Data Analysis (EDA)
                   |
                   v
         Feature Engineering
                   |
          +--------+--------+
          |                 |
          v                 v
   Demand Forecasting   Price Analysis
          |                 |
          +--------+--------+
                   |
                   v
       Inventory Recommendation Logic
                   |
                   v
        Streamlit Dashboard
                   |
                   v
       Business Insights & Decisions
```


## 🛠️ Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Plotly, Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Time-Series Forecasting | Prophet (one model per series, blended with XGBoost) |
| Dashboard | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |
| Testing | Pytest |
| Data Storage | CSV files |


## 📂 Dataset

The project uses a historical retail dataset with sales, prices, demand and inventory:

**Retail Store Inventory and Demand Forecasting**

- Source: [Kaggle — Retail Store Inventory and Demand Forecasting](https://www.kaggle.com/dsv/11895299)
- Data type: Synthetic retail data
- Size: 76,000 rows · 5 stores × 20 products · daily from 2022-01-01 to 2024-01-30
- Fields: date, store, product, category, region, inventory level, units sold, units ordered, price, discount, promotion, competitor pricing, weather, season, epidemic flag and demand.

**Important:** Because the dataset is synthetic, model performance on this data is not evidence of real-world retail performance.

## 🗺️ Project Roadmap

The project is developed incrementally, following an iterative approach.

| Phase | Activities | Deliverable | Status |
|---|---|---|---|
| 1. Project Setup | Define scope, create repository, organize the codebase | Project foundation | ✅ |
| 2. Data Preparation | Select dataset, validate, clean, and transform data | Reusable data pipeline | ✅ |
| 3. Exploratory Analysis | Analyze trends, seasonality, pricing, and inventory | EDA findings and visualizations | ✅ |
| 4. Forecasting | Build baseline and candidate demand forecasting models | Forecasting pipeline | ✅ |
| 5. Price Intelligence | Analyze price behavior and potential demand sensitivity | Pricing analysis module | ✅ |
| 6. Inventory Recommendations | Develop inventory risk indicators and recommendation logic | Recommendation module | ✅ |
| 7. Application Development | Integrate analytics and models into Streamlit | Interactive dashboard | 🚧 |
| 8. Testing & Evaluation | Test functionality and assess model performance | Evaluation results and tested application | 🚧 |
| 9. Documentation | Document methods, limitations, and findings | Final technical documentation | 🚧 |

## 📊 Expected Outcomes

By the end of the project, the intended deliverables are:

- A reproducible retail data preparation pipeline.
- Exploratory analysis of historical retail performance.
- A tested demand forecasting model with documented evaluation metrics.
- A pricing analysis module based on the available data.
- An inventory recommendation component with explicit assumptions.
- An interactive Streamlit dashboard.
- A documented GitHub repository with setup instructions, source code, and results.

The effectiveness of the forecasting and recommendation components will be assessed using measurable evaluation criteria rather than assumed in advance.

## 🧪 Modelling Approach & Results

- **Target:** daily `demand` per store × product. `units_sold` is not used as the target because it is capped by `inventory_level`: it records sales, not true demand.
- **Leakage rule:** same-day `units_sold`, `units_ordered` and `inventory_level` (and `demand` itself) are **only used as lagged values**. Price, discount, promotion, competitor price, weather, season and epidemic are treated as known on the forecast day. A unit test checks this rule.
- **Features (36):** calendar features (with cyclical encoding), demand lags (1/7/14/28 days), rolling mean (7/14/28) and std (7), lagged sales, orders and inventory, effective price, and price vs. competitor.
- **Split:** chronological on unique dates: 70% train (2022-01-29 → 2023-06-24), 15% validation, 15% test (2023-10-13 → 2024-01-30). The first 28 days are dropped because they have no lag history.

**Models:** naive, seasonal naive, 28-day moving average, Ridge regression, XGBoost (pooled across all series, uses lags), **Prophet** (one model per store × product, with promotion, discount, price, competitor price, epidemic and weather as regressors), and a **blend** of Prophet and XGBoost.

**Two-stage evaluation:** all models are first fit on train. Settings are chosen on validation: Prophet with weekly seasonality only (yearly scored worse with < 2 years of history), and a blend weight of 0.7 Prophet / 0.3 XGBoost. All models are then refit on train + validation and scored once on test.

**Test-set results** (`reports/model_metrics.csv`):

| Model | MAE | RMSE | MAPE % | WAPE % |
|---|---|---|---|---|
| **Blend (0.7 Prophet + 0.3 XGBoost)** | **3.20** | **4.43** | **4.8** | **3.2** |
| Prophet | 3.84 | 4.94 | 5.7 | 3.8 |
| XGBoost | 4.80 | 7.38 | 7.3 | 4.8 |
| Ridge regression | 25.47 | 32.87 | 37.4 | 25.5 |
| Moving average (28d) | 33.85 | 42.59 | 53.7 | 33.9 |
| Naive (lag 1) | 39.84 | 51.61 | 53.2 | 39.9 |
| Seasonal naive (lag 7) | 42.56 | 54.50 | 58.9 | 42.6 |

The blend is the production model (`models/demand_model.joblib`). It has 33% less error than XGBoost alone and 92% less than the naive baseline.

Prophet does better than XGBoost because each product gets its own promotion, discount and weather response. XGBoost learns one shared response for all 100 series. The two models make largely different errors (correlation 0.16), so blending them helps.

The data is synthetic, so these numbers describe this dataset, not real-world retail accuracy.

## 📦 Inventory & Promotion Recommendations

**Inventory.** Stock is reviewed daily with an order-up-to policy: expected lead-time demand + z × lead-time forecast error, counting stock already in transit. Expected lead-time demand uses **Prophet's forecast for each day until the next delivery**, including planned promotions. Compared with "lead time × 7-day average", this cuts average stock by 87% (217 → 28 units) at a higher fill rate (99.9%). The settings were chosen by **replaying the policy on the test period** and minimizing holding cost plus lost margin (details: [docs/inventory_settings.md](docs/inventory_settings.md)).

| Setting | Recommended default |
|---|---|
| Supplier lead time | **3 days** (backed by the data: stock arrives about 3 days after orders) |
| Service level | **99.9%** Clothing, Furniture, Toys · **99.5%** Electronics · **90%** Groceries (spoilage) |
| Overstock threshold (days of cover) | Electronics 7 · Clothing 6 · Furniture 8 · Toys 12 · Groceries 7 |

**Promotions and discounts.** For each store × product, the demand model predicts demand for every promotion × discount option. The option with the highest expected profit is recommended, capped by stock on hand and net of a 10% promotion cost. Margins and costs are documented assumptions in `src/business_assumptions.py`.

**Decision support.** Every recommendation comes with a plain-language explanation, for example: *"Stock covers the lead time but is below the target of 623 units. Order 11 units to keep a 99.9% service level."*

## 🚀 Getting Started

### Prerequisites

- Python 3.10
- Git, pip, and a code editor such as VS Code

### Installation

```bash
git clone https://github.com/HimanshuSomvanshi/Retail-Store-Inventory-and-Demand-Forecasting.git
cd Retail-Store-Inventory-and-Demand-Forecasting
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run_pipeline.py            # runs 01_eda -> 02_preprocessing -> 03_modelling (about 5 min)
python run_pipeline.py --skip-eda # only preprocessing + modelling
pytest                            # run the unit tests
```

Outputs:
- `data/processed/`: cleaned data, `features.csv`, `train/val/test.csv`, `encoding_map.json`
- `models/demand_model.joblib`: trained blended demand model (Prophet + XGBoost)
- `reports/`: model metrics, forecasts, inventory settings and backtest, inventory and promotion recommendations

The trained model (`models/demand_model.joblib`) and the reports are included in the repo, so the dashboard works right after cloning. The large generated data splits (`features.csv`, `train/val/test.csv`) are git-ignored; re-create them with `python run_pipeline.py`.

### For the dashboard (Streamlit)

See [docs/streamlit_integration.md](docs/streamlit_integration.md). In short:

```python
from src.app_api import load_default_data, run_recommendations, validate_upload
result = run_recommendations(load_default_data(), lead_time_days=3)
result["inventory"], result["promotions"], result["settings"]
```

## 🗂️ Project Structure

```text
├── data/
│   ├── raw/sales_data.csv
│   └── processed/                    # pipeline outputs
├── notebooks/
│   ├── 01_eda.ipynb                  # exploratory analysis only
│   ├── 02_preprocessing.ipynb        # cleaning, features, split, encoding
│   └── 03_modelling.ipynb            # forecasting, inventory backtest, recommendations
├── src/
│   ├── config.py                     # paths, target, split ratios
│   ├── data/ingestion.py             # load / clean / validate
│   ├── data/preprocessing.py         # chronological split, encoders
│   ├── features/feature_engineering.py
│   ├── models/demand_forecasting.py  # baselines, Ridge, XGBoost
│   ├── models/prophet_model.py       # one Prophet model per series
│   ├── models/ensemble.py            # Prophet + XGBoost blend
│   ├── models/model_evaluation.py    # MAE, RMSE, MAPE, WAPE
│   ├── business_assumptions.py       # margins, holding costs, lead time
│   ├── app_api.py                    # entry point for the Streamlit app
│   ├── pricing/price_analysis.py     # descriptive price intelligence
│   ├── pricing/promotion_recommendations.py
│   ├── recommendations/inventory_simulation.py   # settings backtest
│   ├── recommendations/inventory_recommendations.py
│   └── recommendations/explanations.py           # plain-language text
├── tests/test_pipeline.py
├── models/  reports/  docs/
├── run_pipeline.py                   # runs the 3 notebooks in order
├── requirements.txt
└── README.md
```

## 🔮 Future Enhancements

Next steps for the team:

- Rolling-origin backtest (several test windows) to confirm accuracy and inventory gains.
- Hyperparameter tuning for XGBoost.
- Promotion-calendar input in the dashboard (the inventory gains depend on knowing planned promotions).
- Order costs and minimum order quantities in the inventory policy.
- Sensitivity analysis of the business assumptions (margins, holding costs).
- Faster app response (caching, parallel Prophet fitting).

Longer-term extensions: automated data ingestion, a relational database, automated retraining and cloud deployment.

## ⚠️ Disclaimer

This project is developed for academic and learning purposes. Forecasts and recommendations are decision-support outputs, not guaranteed business outcomes. Their reliability depends on data quality, feature availability, modeling assumptions, and evaluation results.

---

## 👨‍💻 Project Information

**Project:** Retail Store Inventory & Demand Forecasting  
**Domain:** Retail Analytics, Machine Learning, and Decision Support  
**Application:** Streamlit Web Dashboard  
**Status:** In Development (dashboard in progress)

Screenshots of the dashboard will be added once it is complete.
