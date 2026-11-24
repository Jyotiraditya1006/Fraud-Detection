# Multi-Phase Financial Fraud & Anomaly Detection System 🛡️

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-blue.svg?style=flat)]()
[![Deep Learning](https://img.shields.io/badge/Unsupervised-Autoencoders-red.svg?style=flat)]()
[![SMOTE](https://img.shields.io/badge/Imbalance-SMOTE%20Oversampling-green.svg?style=flat)]()
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Production financial anomaly and fraud detection engine incorporating SMOTE class imbalance compensation, supervised gradient boosting (XGBoost), and unsupervised Deep Learning reconstruction autoencoders.**

---

## 📌 Executive Overview

Financial transaction fraud detection presents an extreme class imbalance problem, where fraudulent records typically constitute $< 0.2\%$ of total volume. Standard loss functions and naive classifiers optimize for majority class accuracy while missing catastrophic financial anomalies.

This system implements a **multi-phase hybrid detection framework**:
1. **Supervised Stream (SMOTE + XGBoost):** Synthetic Minority Over-sampling Technique (SMOTE) generates synthetic interpolated points along minority decision boundaries, drastically boosting minority recall without excessive false positives.
2. **Unsupervised Stream (Reconstruction Autoencoders):** A deep neural bottleneck network trained exclusively on legitimate non-fraud transactions. High reconstruction loss ($\mathcal{L}_{\text{MSE}} > \tau$) dynamically flags novel, previously unseen zero-day fraud patterns.
3. **Streamlit Deployment Dashboard:** Interactive risk attribution UI allowing fraud analysts to inspect transaction probabilities and feature reconstruction errors.

---

## 🏗️ Multi-Phase Pipeline Architecture

```mermaid
flowchart TD
    Raw[Raw High-Frequency Financial Transactions] --> Pre[Feature Normalization & PCA Scaling]
    Pre --> Split[Stratified Train/Test Split]

    subgraph Supervised_Path [Supervised Detection Pipeline]
        Split --> SMOTE[SMOTE: Synthetic Minority Oversampling]
        SMOTE --> XGB[XGBoost Gradient Boosting Classifier]
        XGB --> ProbOut[Calibrated Fraud Probability]
    end

    subgraph Unsupervised_Path [Unsupervised Anomaly Pipeline]
        Split --> LegitOnly[Filter Normal Transactions]
        LegitOnly --> Autoencoder[Deep Reconstruction Autoencoder Core]
        Autoencoder --> ReconLoss{Reconstruction Error > Threshold?}
        ReconLoss -->|Yes| AnomalyFlag[Zero-Day Anomaly Alert]
        ReconLoss -->|No| NormalFlag[Verified Normal]
    end

    ProbOut & AnomalyFlag --> Dashboard[Streamlit Financial Command Dashboard]
```

---

## 📈 Multi-Phase Evolution

- **Phase 1: Baseline Random Forest:** Identified severe recall failure ($< 60\%$) on raw imbalanced distributions.
- **Phase 2: AML SMOTE Implementation:** Synthesized boundary minority instances, increasing recall to $> 92\%$ with optimal F1 tradeoff.
- **Phase 3: Deep Autoencoder Core:** Unsupervised bottleneck neural net capturing subtle non-linear topological distortions in credit card transaction flows.
- **Phase 4: Operational Dashboard:** Interactive Streamlit interface with live threshold slider, confusion matrix visualizer, and single-transaction inspection.

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Machine Learning:** `xgboost`, `scikit-learn`, `imblearn` (SMOTE)
- **Deep Learning:** `tensorflow` / `keras` / `pytorch`
- **Visualization & UI:** `streamlit`, `matplotlib`, `seaborn`, `pandas`, `numpy`

---

## 🚀 Quickstart & Setup

### 1. Clone the repository
```bash
git clone https://github.com/Jyotiraditya1006/Fraud-Detection.git
cd Fraud-Detection
```

### 2. Set up virtual environment
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch the Streamlit dashboard
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** to evaluate transactions.

---

## 📜 License
Distributed under the MIT License. See [LICENSE](LICENSE) for details.
