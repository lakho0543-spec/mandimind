 <div align="center">

# 🌾 MandiMind

### Pakistan Crop Price & Supply-Shock Intelligence Platform

**From agricultural data to intelligent market decisions.**

An applied data science platform that forecasts crop prices, detects unusual market movements, analyzes geographical supply risks, and helps farmers evaluate whether to **SELL, HOLD, or STORE** their harvest.

[![Live Demo](https://img.shields.io/badge/🚀_LIVE_DEMO-Launch_MandiMind-16A34A?style=for-the-badge)](https://mandimind-pakistan.streamlit.app)

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Forecasting-189E6C?style=flat-square)](https://xgboost.readthedocs.io/)
[![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/Data-Open_Sources-blue?style=flat-square)](data/DATA_SOURCES.md)

</div>

---

## 01. The Problem

Agricultural markets are unpredictable.

Farmers make critical selling decisions while facing changing crop prices, weather conditions, fuel costs, currency fluctuations, and regional supply disruptions.

Raw market data alone does not answer the questions that matter:

- Will the price of my crop increase or decrease?
- Is the current market price unusual?
- Which districts face higher supply-related risks?
- How could adverse weather or rising fuel costs affect prices?
- Should I sell now, hold, or store my harvest?

**MandiMind turns agricultural market data into an interactive decision-support system.**

Rather than presenting disconnected charts, it combines forecasting, anomaly detection, geographical analysis, and scenario simulation into one platform.

## 02. Explore the Platform

| Module | What it does |
|---|---|
| 🔮 Price Forecasting | Per-commodity XGBoost forecasting with walk-forward backtesting |
| 🚨 Supply-Shock Detection | Isolation Forest anomaly detection with understandable explanations |
| 🗺️ Pakistan Risk Map | Interactive vector map with K-Means district risk clusters |
| 🤖 AI Market Advisor | Sell, Hold, or Store recommendations |
| 🧪 What-If Simulator | Explore hypothetical weather, fuel, and foreign-exchange shocks |
| 🌐 Bilingual Interface | English and Urdu user experience |

## 03. Machine Learning Architecture

MandiMind uses multiple analytical approaches instead of relying on a single predictive model.

### A. Crop Price Forecasting

**Algorithm:** XGBoost

Separate forecasting models are trained for individual commodities.

The evaluation process uses walk-forward backtesting to assess predictive performance over successive historical periods.

Key capabilities:

- Commodity-specific model training.
- Historical price feature engineering.
- Time-aware model evaluation.
- Naive baseline comparison.
- Per-commodity performance reporting.

### B. Anomaly Detection

**Algorithm:** Isolation Forest

Detects unusual market observations that may indicate abnormal price movements or potential supply disruptions.

The platform translates detected anomalies into plain-language explanations to make the results more accessible.

### C. Geospatial Risk Analysis

**Algorithm:** K-Means Clustering

Groups districts according to their modeled risk characteristics.

The resulting clusters are visualized through an interactive map of Pakistan, making geographical patterns easier to explore.

### D. AI-Assisted Decision Support

The AI Advisor brings analytical outputs into a more practical decision-making interface.

It supports:

- Sell / Hold / Store guidance.
- Market condition interpretation.
- Forecast-based insights.
- Plain-language explanations.

Recommendations should be treated as decision support, not guaranteed market predictions.

### E. What-If Simulation

Explore hypothetical changes to:

- Weather conditions.
- Fuel prices.
- Foreign exchange rates.

The simulator helps users investigate how external shocks could affect modeled market conditions.

---

## 04. Model Evaluation — The Honest Results

A predictive model should not be judged by how impressive its accuracy sounds.

It should be judged against a meaningful baseline.

MandiMind explicitly compares its commodity forecasting models against a naive baseline.

**Current documented evaluation:**

| Evaluation outcome | Commodities |
|---|---|
| Model outperforms baseline | 3 of 15 |
| Model underperforms baseline | 12 of 15 |

The three commodities where the model currently outperforms the baseline:

| Commodity | Improvement over baseline |
|---|---:|
| Wheat | +10.4% |
| Eggs | +3.9% |
| Poultry | +1.7% |

*These are the project's documented relative performance improvements, not percentage-point increases in accuracy.*

Why publish these results?

Because a model that underperforms a simple baseline should not be presented as a successful forecasting system.

This finding provides an opportunity to investigate:

- Commodity-specific market behavior.
- Historical data limitations.
- Feature relevance.
- Model generalization.
- Forecasting horizon.
- Seasonal patterns.

**The objective is not to make every model look successful. It is to understand where machine learning actually adds value.**

---

## 05. Data Engineering & Sources

The platform uses documented external datasets and a reproducible processing pipeline.

| Source | Purpose | Licence |
|---|---|---|
| WFP Pakistan Food Prices (HDX) | Historical food-price observations | CC BY-IGO |
| Open-Meteo Historical Weather API | Historical weather information | CC BY 4.0 |

Data provenance is documented in:

`data/DATA_SOURCES.md`

The documentation includes:

- Source attribution.
- Licensing information.
- SHA-256 checksums.
- Dataset tracking.

### Data Processing Pipeline

The project separates data ingestion, transformation, modeling, and application delivery.

```text
        EXTERNAL DATA
              |
       +------+------+
       |             |
   WFP Prices    Weather Data
       |             |
       +------+------+
              |
       DATA INGESTION
              |
       DATA CLEANING
              |
     FEATURE ENGINEERING
              |
       +------+------+
       |             |
   Forecasting   Anomaly Detection
    (XGBoost)   (Isolation Forest)
       |             |
       +------+------+
              |
      RISK CLUSTERING
         (K-Means)
              |
       ANALYTICAL OUTPUTS
              |
       STREAMLIT APP
              |
     +--------+--------+
     |        |        |
  Forecast  Risk Map  AI Advisor
     |        |        |
     +--------+--------+
              |
       DECISION SUPPORT
```

---

## 06. Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.11 |
| Data Processing | pandas |
| Machine Learning | XGBoost, scikit-learn |
| Forecasting | Prophet |
| Anomaly Detection | Isolation Forest |
| Clustering | K-Means |
| Application | Streamlit |
| Visualization | Plotly |
| Reporting | ReportLab, openpyxl |
| Testing | pytest |

---

## 07. Project Structure

```text
mandimind/
│
├── .github/
│   └── workflows/          # Automated CI workflows
│
├── .streamlit/             # Streamlit configuration
│
├── app/
│   ├── main.py             # Main application
│   └── pdf_generator.py    # PDF reporting
│
├── data/
│   ├── DATA_SOURCES.md     # Data provenance and licences
│   ├── raw/                # Source datasets
│   └── processed/          # Processed analytical datasets
│
├── pipeline/
│   ├── ingest.py           # Data ingestion
│   ├── clean.py            # Data cleaning
│   ├── merge.py            # Dataset integration
│   ├── features.py         # Feature engineering
│   ├── model.py            # Forecasting models
│   ├── anomaly.py          # Anomaly detection
│   └── cluster.py          # Geographical clustering
│
├── tests/                  # Automated tests
│
├── requirements.txt
├── runtime.txt
└── README.md
```

*Generated datasets, model artifacts, and deployment-specific files may be maintained separately or excluded through Git configuration.*

---

## 08. Run Locally

### Prerequisites

- Python 3.11
- Git
- pip

### Installation

```bash
git clone https://github.com/lakho0543-spec/mandimind.git

cd mandimind

python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app/main.py
```

The application will be available at:

`http://localhost:8501`

### Run Tests

```bash
pytest -q
```

The project README's latest documented test status is 15 passing tests.

---

## 09. Current Limitations & Future Development

MandiMind is an evolving data science platform.

Its current forecasting results demonstrate that predictive performance varies significantly between commodities.

Future engineering priorities include:

- Improving commodity-specific forecasting performance.
- Investigating additional historical market features.
- Evaluating alternative forecasting algorithms.
- Improving anomaly validation.
- Strengthening geographical risk indicators.
- Expanding data coverage and validation.
- Improving the explainability of recommendations.

Model performance will continue to be evaluated against appropriate baselines rather than relying on unsupported accuracy claims.

---

## 10. Why MandiMind?

This project brings together several important areas of applied data science:

- Real-world data acquisition and preparation.
- Time-series forecasting.
- Machine learning evaluation.
- Unsupervised anomaly detection.
- Geospatial clustering.
- Interactive data visualization.
- AI-assisted decision support.
- Reproducible data engineering.

**The goal is to make agricultural intelligence more accessible, understandable, and useful.**

---

<div align="center">

## 🌾 Turning Data Into Better Decisions.

**MandiMind — Pakistan Crop Price & Supply-Shock Intelligence**

[🚀 Launch Live Platform](https://mandimind-pakistan.streamlit.app)

[GitHub Repository](https://github.com/lakho0543-spec/mandimind) · [Developer Portfolio](https://getverse.dev/)

*Designed and engineered by Abdul Malik Lakho.*

</div>
