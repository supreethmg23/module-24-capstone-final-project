# Walmart Weekly Sales — Predicting High-Sales Weeks

**Author:** Supreeth  
**Dataset:** [Walmart Dataset — Kaggle](https://www.kaggle.com/datasets/yasserh/walmart-dataset)  
**Notebook:** [walmart_capstone_final.ipynb](walmart_capstone_final.ipynb)

---

## Overview

Every week, retail store managers make critical decisions — how much inventory to order, how many staff to schedule, which promotions to run. Making these decisions reactively, after the sales numbers come in, is too late. Making them proactively, based on prediction, saves money and improves operations.

This project builds a machine learning system that predicts whether a given week at a Walmart store will be a **high-sales week or a low-sales week** — before it happens. Using historical weekly sales data from 45 stores across 143 weeks, combined with economic indicators like fuel prices, unemployment rates, and the Consumer Price Index (CPI), the model learns the patterns that drive strong retail performance.

The goal is not just a high-accuracy model. It is to extract actionable business insights that a retail operations team can act on.

---

## Business Questions

1. **Can we predict a high-sales week before it happens?** — Enables proactive inventory and staffing decisions
2. **Does a holiday week guarantee high sales, or do other factors matter more?** — Helps separate assumption from evidence
3. **Which stores consistently underperform, even during peak periods?** — Identifies candidates for operational review
4. **How much do economic conditions (fuel price, CPI, unemployment) affect sales?** — Useful for macro-level planning
5. **If we could only monitor 3–4 variables, which ones matter most?** — Answered using feature importance from the best model

---

## Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Walmart Dataset](https://www.kaggle.com/datasets/yasserh/walmart-dataset) |
| Records | 6,435 rows |
| Stores | 45 |
| Time period | February 2010 – October 2012 |
| Features | Store, Date, Weekly_Sales, Holiday_Flag, Temperature, Fuel_Price, CPI, Unemployment |

The dataset captures 4 key holiday events per year: Super Bowl, Labour Day, Thanksgiving, and Christmas.

---

## Problem Framing

The problem is framed as **binary classification**: predict whether a week will be a **high-sales week** (weekly sales at or above the median) or a **low-sales week**. This is more directly actionable than predicting an exact sales figure — it maps to a clear business decision: *should we plan for a strong week or a normal one?*

> **Note on data leakage:** `Store_Avg_Sales` was intentionally excluded as a feature. Although it would be a strong predictor, it is computed from the same sales values we are predicting — using it would inflate performance in a way that would not hold up in real deployment.

---

## Technical Approach

### Feature Engineering
The following features were engineered from the raw dataset:
- `Month`, `Quarter`, `Week_of_Year` — extracted from the Date column to capture seasonality
- `Is_Q4` — binary flag for October–December, the peak holiday shopping period
- `Store` and `Holiday_Flag` converted to string for one-hot encoding

### Preprocessing Pipeline
All models use a consistent scikit-learn `Pipeline` and `ColumnTransformer`:
- Numerical features → Median imputation → StandardScaler (mean=0, std=1)
- Categorical features → Mode imputation → OneHotEncoder (45 store columns + 2 holiday columns)

The pipeline is fit on training data only, ensuring no information leaks into the test set.

### Models Trained

| Model | Type | Notes |
|---|---|---|
| Logistic Regression | Linear | Simple, interpretable baseline |
| Decision Tree | Tree-based | Visual rule-based decisions, depth=6 |
| Random Forest | Ensemble | 100 trees, strong feature importance output |
| XGBoost | Gradient Boosting | Sequential error correction |
| Gradient Boosting | Gradient Boosting | sklearn implementation for comparison |
| Neural Network (Keras) | Deep Learning | 100→64 Dense layers, Dropout, sigmoid output |
| Voting Classifier | Ensemble | Soft voting: LR + RF + XGBoost |

### Evaluation Metrics
- **F1 Score** — primary metric; balances precision and recall
- **ROC-AUC** — measures ability to separate high from low sales weeks
- **Accuracy** — overall correctness
- **5-fold Cross-Validation** — ensures stable, reliable performance estimates
- **GridSearchCV** — used to tune hyperparameters on the best-performing model

---

## Key Findings

1. **High-sales weeks are highly predictable.** The best models achieve strong F1 and ROC-AUC scores, meaning retail managers can rely on these predictions for planning decisions.

2. **Store identity is the strongest predictor.** When feature importances are aggregated across all 45 one-hot encoded store columns, store identity accounts for 95.26% of total importance. This confirms that structural factors — store size, location, format — drive weekly performance far more than any external economic variable.

3. **Holidays help but do not guarantee high sales.** Holiday weeks are high-sales weeks 54.9% of the time vs 49.6% for non-holiday weeks — a modest gap that does not justify using the holiday flag as a standalone planning trigger.

4. **Economic factors are secondary signals.** CPI has the strongest correlation with sales outcomes among the economic variables, but the relationship is modest. CPI and unemployment are best used as macro-level early warning indicators rather than week-to-week predictors.

5. **Seasonality matters.** Week_of_Year ranks among the top 4 most important features, confirming the annual retail cycle is a pattern the model captures reliably.

6. **Ensemble models outperform single models.** XGBoost (F1: 0.960), Random Forest (0.951), and the Voting Classifier (0.952) all outperform Logistic Regression (0.924) and Decision Tree (0.708), validating the use of ensemble methods for this problem.

---

## Results

| Model | F1 Score | ROC-AUC | CV-F1 |
|---|---|---|---|
| Logistic Regression | 0.924 | 0.986 | 0.944 |
| Decision Tree | 0.708 | 0.708 | 0.766 |
| Random Forest | 0.951 | 0.993 | 0.954 |
| **XGBoost** | **0.960** | **0.995** | **0.960** |
| Gradient Boosting | 0.927 | 0.987 | 0.937 |
| Neural Network | 0.949 | 0.992 | N/A |
| Voting Classifier | 0.952 | 0.994 | 0.956 |

**Best model: XGBoost** — F1: 0.960, ROC-AUC: 0.995, CV-F1: 0.960

This means the model correctly identifies high-sales weeks 96% of the time — reliable enough for production planning decisions.

---

## Business Recommendations

1. **Use the model for weekly planning** — XGBoost achieves 96.0% F1; deploy predictions 1–2 weeks ahead to inform stock orders and staffing rosters
2. **Investigate bottom 5 stores** — Stores 33, 44, 5, 36, and 38 consistently underperform; review store format, location, and product mix
3. **Do not rely on holiday flag alone** — holidays add only ~5 percentage points to high-sales probability (54.9% vs 49.6%); the full model is needed for reliable decisions
4. **Monitor CPI and unemployment trends** — these are the strongest economic signals after store identity; sustained shifts should trigger planning reviews
5. **Enrich the dataset in the next iteration** — adding store size, department-level sales, competitor proximity, and promotional activity would likely improve performance further

---

## Next Steps

- **Time-aware train/test split** — use data up to a cutoff date for training and future weeks for testing, to better simulate real deployment
- **Regression variant** — predict the actual sales figure rather than high/low to enable more granular planning
- **Snowflake integration** — given the retail data infrastructure already in place, this model could be operationalized by reading weekly feature data from a Snowflake table and writing predictions back as a scheduled pipeline
- **API deployment** — wrap the best model in a FastAPI service so store managers can query predictions via a simple interface

---

## Project Structure

```
├── README.md                        ← This file
├── walmart_capstone_final.ipynb     ← Full technical notebook
└── Walmart.csv                      ← Dataset (download from Kaggle link above)
```

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/supreethmg23/walmart-capstone-final

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow

# 3. Place Walmart.csv in the same directory as the notebook

# 4. Open and run the notebook
jupyter notebook walmart_capstone_final.ipynb
```

---

## Author

**Supreeth**  
Data Engineer | 10+ years in Big Data — AWS, Snowflake, Python, Spark  
Currently working in retail domain  
Master's — Worcester Polytechnic Institute (WPI)
