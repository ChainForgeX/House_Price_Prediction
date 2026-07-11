<div align="center">

# 🏠 House Price Prediction

**An end-to-end Machine Learning project predicting California housing prices using multiple regression algorithms**

<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
<img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>

<br/>

![Dataset](https://img.shields.io/badge/Dataset-California_Housing-blue?style=flat)
![Samples](https://img.shields.io/badge/Samples-20%2C640-green?style=flat)
![Models](https://img.shields.io/badge/Models-3_Compared-orange?style=flat)
![License](https://img.shields.io/badge/License-MIT-brightgreen?style=flat)

<br/>

> **Complete ML lifecycle — EDA, preprocessing, model training, cross-validation, hyperparameter tuning, feature importance, and model persistence.**

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Objectives](#-objectives)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [ML Pipeline](#-ml-pipeline)
- [Models](#-models)
- [Evaluation Metrics](#-evaluation-metrics)
- [Best Model](#-best-model)
- [Feature Importance](#-feature-importance)
- [Model Persistence](#-model-persistence)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Screenshots](#-screenshots)
- [Skills Demonstrated](#-skills-demonstrated)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 📖 Overview

House prices are influenced by numerous factors — location, income levels, population density, and housing characteristics. This project trains and compares multiple regression algorithms to accurately predict **median house prices** using the **California Housing Dataset** from Scikit-learn.

Rather than relying on a single model, this project follows a **professional ML workflow**: comparing multiple algorithms, validating with cross-validation, tuning hyperparameters with GridSearchCV, and persisting the best model with Joblib.

---

## 🎯 Objectives

- Perform Exploratory Data Analysis (EDA) and statistical profiling
- Visualize housing trends and feature relationships
- Build and compare multiple regression models
- Validate performance with 5-Fold Cross Validation
- Optimize the best model using GridSearchCV
- Identify the most influential features via feature importance
- Persist the trained model for future inference

---

## 📊 Dataset

**Source:** Scikit-learn built-in — `sklearn.datasets.fetch_california_housing`

### Dataset Statistics

| Property | Value |
|---|---|
| Total Samples | 20,640 |
| Features | 8 |
| Target Variable | Median House Value (USD) |
| Missing Values | None |

### Feature Descriptions

| Feature | Description |
|---|---|
| `MedInc` | Median income in the block group |
| `HouseAge` | Median age of houses in the block |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` | Block group latitude |
| `Longitude` | Block group longitude |

**Target:** `MedHouseVal` — Median house value in hundreds of thousands of dollars.

---

## 📁 Project Structure

```bash
HousePricePrediction/
│
├── notebooks/
│   └── HousePricePrediction.ipynb    # Full ML pipeline notebook
│
├── models/
│   └── house_price_model.pkl         # Serialized best model
│
├── images/
│   ├── actual_vs_predicted_house_prices.png
│   ├── box_plot_of_features.png
│   ├── correlation_heatmap.png
│   ├── correlation_with_house_price.png
│   ├── distribution_of_house_prices.png
│   ├── feature_distribution.png
│   ├── feature_importance.png
│   ├── median_income_vs_house_price.png
│   ├── model_comparison.png
│   └── pair_plot.png
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🔄 ML Pipeline

```mermaid
flowchart TD
    A[📦 Load California Housing Dataset] --> B[🔍 Exploratory Data Analysis]
    B --> C[📈 Data Visualization]
    C --> D[⚙️ Preprocessing\nStandardScaler + Train-Test Split]
    D --> E[🤖 Train Multiple Models]
    E --> F[📏 Evaluate with MAE / MSE / RMSE / R²]
    F --> G[🔬 5-Fold Cross Validation]
    G --> H[🔧 GridSearchCV Hyperparameter Tuning]
    H --> I[🏆 Select Best Model]
    I --> J[📊 Feature Importance Analysis]
    J --> K[💾 Persist Model with Joblib]
```

---

## 🔍 Exploratory Data Analysis

The following analyses were performed before model training:

- Statistical summary (mean, std, min, max, percentiles)
- Missing value detection
- Duplicate value detection
- Correlation analysis between all features
- Feature relationship visualization

### Visualizations Generated

| Visualization | File | Purpose |
|---|---|---|
| Distribution of House Prices | `distribution_of_house_prices.png` | Understand target variable spread |
| Correlation Heatmap | `correlation_heatmap.png` | Identify multicollinearity between features |
| Correlation with House Price | `correlation_with_house_price.png` | Per-feature correlation to target |
| Median Income vs House Price | `median_income_vs_house_price.png` | Explore the strongest predictor |
| Feature Distribution | `feature_distribution.png` | Check for skewness and outliers |
| Box Plot of Features | `box_plot_of_features.png` | Outlier detection per feature |
| Pair Plot | `pair_plot.png` | Pairwise feature relationships |
| Feature Importance | `feature_importance.png` | Post-training predictor ranking |
| Model Comparison | `model_comparison.png` | Performance comparison across models |
| Actual vs Predicted Prices | `actual_vs_predicted_house_prices.png` | Visual accuracy of best model |

---

## ⚙️ Data Preprocessing

| Step | Technique |
|---|---|
| Feature Selection | Selected all 8 features |
| Train-Test Split | 80% train / 20% test |
| Feature Scaling | `StandardScaler` — zero mean, unit variance |
| Data Leakage Prevention | Scaler fit only on training set |

---

## 🤖 Models

Three regression algorithms were trained and compared:

| Model | Type | Notes |
|---|---|---|
| **Linear Regression** | Parametric | Baseline model |
| **Decision Tree Regressor** | Non-parametric | Prone to overfitting without tuning |
| **Random Forest Regressor** | Ensemble | Best performer — tuned with GridSearchCV |

---

## 📏 Evaluation Metrics

Each model was evaluated on four metrics:

| Metric | Formula | Interpretation |
|---|---|---|
| **MAE** | Mean Absolute Error | Average absolute deviation from true value |
| **MSE** | Mean Squared Error | Penalizes large errors more heavily |
| **RMSE** | √MSE | Same unit as target — easier to interpret |
| **R² Score** | 1 - SS_res/SS_tot | Proportion of variance explained (1.0 = perfect) |

---

## 🔬 Model Validation

- **5-Fold Cross Validation** — ensures performance generalizes beyond a single train-test split
- **GridSearchCV** — exhaustive hyperparameter search over `n_estimators`, `max_depth`, and `min_samples_split` for the Random Forest model

---

## 🏆 Best Model

After evaluating all three algorithms, the **Random Forest Regressor** achieved the best overall performance on the California Housing Dataset — highest R² score and lowest RMSE across both validation and test sets.

---

## 📊 Feature Importance

Random Forest provides feature importance scores, ranking each feature's contribution to predictions.

**Key findings:**

- `MedInc` (Median Income) — strongest single predictor of house prices
- `Latitude` & `Longitude` — geographic location significantly impacts predictions
- `HouseAge`, `AveRooms`, `AveOccup` — secondary contributors

---

## 💾 Model Persistence

The trained model is serialized using **Joblib** for future inference without retraining.

```python
import joblib

# Save
joblib.dump(best_model, "models/house_price_model.pkl")

# Load
model = joblib.load("models/house_price_model.pkl")
predictions = model.predict(X_new)
```

---

## 🛠 Tech Stack

| Category | Libraries |
|---|---|
| **Language** | Python 3.11 |
| **Data Manipulation** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn |
| **Model Persistence** | Joblib |
| **Environment** | Jupyter Notebook / JupyterLab |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/Jeevan9898/HousePricePrediction.git
cd HousePricePrediction

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter lab
```

Open `notebooks/HousePricePrediction.ipynb` and run all cells.

---

## 📸 Screenshots

### Distribution of House Prices
![Distribution of House Prices](images/distribution_of_house_prices.png)

### Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)

### Correlation with House Price
![Correlation with House Price](images/correlation_with_house_price.png)

### Median Income vs House Price
![Median Income vs House Price](images/median_income_vs_house_price.png)

### Feature Distribution
![Feature Distribution](images/feature_distribution.png)

### Box Plot of Features
![Box Plot of Features](images/box_plot_of_features.png)

### Pair Plot
![Pair Plot](images/pair_plot.png)

### Feature Importance
![Feature Importance](images/feature_importance.png)

### Model Comparison
![Model Comparison](images/model_comparison.png)

### Actual vs Predicted House Prices
![Actual vs Predicted](images/actual_vs_predicted_house_prices.png)

---

## 🎓 Skills Demonstrated

- Exploratory Data Analysis & Statistical Profiling
- Data Visualization (Matplotlib, Seaborn)
- Feature Engineering Fundamentals
- Data Preprocessing & Leakage Prevention
- Regression Algorithm Comparison
- Model Evaluation (MAE, MSE, RMSE, R²)
- Cross Validation & Hyperparameter Tuning
- Feature Importance Analysis
- Model Persistence with Joblib
- Professional End-to-End ML Workflow

---

## 🔮 Future Improvements

- [ ] Streamlit Web Application for live predictions
- [ ] XGBoost & LightGBM model comparison
- [ ] Advanced Feature Engineering
- [ ] SHAP values for model explainability
- [ ] Gradient Boosting experiments
- [ ] Docker containerization for deployment

---

## 👤 Author

**Jeevan Yadav**

[![Portfolio](https://img.shields.io/badge/Portfolio-000?style=flat&logo=vercel&logoColor=white)](https://jeevan-yadav.vercel.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Jeevan9898-181717?style=flat&logo=github)](https://github.com/Jeevan9898)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Jeevan_Yadav-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/jeevan-yadav-b664952b5)

---

<div align="center">

**⭐ If this project helped you understand the ML workflow, consider giving it a star.**

</div>
