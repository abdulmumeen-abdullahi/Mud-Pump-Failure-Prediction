# Mud Pump Predictive Maintenance: Pre-Failure Warning Detection

## Overview

This project investigates the viability of using machine learning to detect **pre-failure warning states** in mud pump sensor data before prolonged failure events occur. 

Formulated as a highly imbalanced, time-dependent predictive maintenance classification task, the project aims to distinguish between:
*   **Class 0:** Normal operation (98.7% of observations)[cite: 1].
*   **Class 1:** Pre-failure warning (1.3% of observations)[cite: 1].

Crucially, this project employs chronological, event-aware cross-validation to prevent data leakage. The current baseline experiments reveal that separating the 6-hour warning window from normal operation is a remarkably difficult task using the existing sensor schema, establishing a strong foundation for future physically-informed feature engineering.

---

## Research Objectives

The primary research question is: **Can machine learning models reliably detect a pre-failure warning state from mud pump sensor measurements before a prolonged STOP event?**

To answer this, the project systematically evaluates:
1. The predictive signal of rolling sensor variables regarding upcoming failure episodes.
2. The ranking capabilities of classical ML models (Logistic Regression, Random Forest, XGBoost, Decision Tree) on rare events[cite: 2].
3. The effectiveness of synthetic oversampling (SMOTE) for class balancing[cite: 2].
4. The temporal generalization of models across chronological development folds and a final holdout set[cite: 2].

---

## 1. Dataset & Target Definition

### 1.1 Primary Data (Mud Pump A)
The primary development dataset consists of hourly sensor logs from Mud Pump A sensor dataset sourced from a [GitHub repository](https://github.com/blackprince001/mud-pump-failure-forecasting/tree/main/datasets). To maintain industrial confidentiality, the author synthesized this data from original closed-source logs. However, it retains a highly accurate statistical resemblance to the real-world equipment, including its natural class imbalance. The dataset contains 8,785 raw observations. Features include mud flow, suction pressure, pump speed, current, and cylinder temperatures. Redundant speed measurements are dropped to prevent multicollinearity.

### 1.2 Target Labeling
The prediction target (`Target_Warning`) represents a short warning window preceding a failure:
*   **Failure Proxy:** Contiguous non-RUN episodes lasting **more than 24 hours** are assumed to be physical equipment failures.
*   **Warning Window:** The 6 hours immediately preceding the failure timestamp are labeled as `Target_Warning = 1`. 

*Note: The >24-hour rule is a labeling assumption, not a guarantee of mechanical failure.*

### 1.3 Data Leakage Prevention
To ensure a realistic deployment scenario, the target is generated *before* non-RUN observations are removed from the dataset. This allows the model to train on the active `RUN` states leading up to a failure without accidentally learning from the `STOP` state itself.

---

## 2. Feature Engineering

The preprocessing pipeline generates time-aware rolling statistics. Because timestamps can contain gaps, rolling windows are strictly defined by actual time durations rather than row counts:
*   **3-Hour Features:** Rolling mean and standard deviation for all physical sensors.
*   **24-Hour Features:** Rolling mean and standard deviation for all physical sensors.
*   **Is_Transient:** A binary indicator triggered when the 3-hour rolling standard deviation of the primary pump speed exceeds 2.0 RPM, designed to capture unstable short-term behavior.

After processing and dropping initial NaNs, the final modeling dataset contains 6,948 rows with 15 distinct failure-warning events.

---

## 3. Evaluation Strategy

### 3.1 Metrics for Severe Imbalance
Because the warning class comprises only 1.3% of the data, standard accuracy is dangerously misleading. A trivial model predicting only "Normal" achieves ~98.7% accuracy. Therefore, this project prioritizes:
*   **Average Precision (AP) & PR-AUC:** The primary metrics for positive-class ranking.
*   **Matthews Correlation Coefficient (MCC):** A robust single-value measure for imbalanced binary classification.
*   **Recall, Precision, and F1:** To evaluate operational viability at specific thresholds.

### 3.2 Event-Aware Chronological Validation
To mimic real-world deployment, data is split into chronological development folds based on the 15 independent failure events. For example, Fold 1 trains on data from September 2024 to January 2025 and validates on January 2025 to March 2025. Treating adjacent rows as independent samples would yield overly optimistic results.

---

## 4. Modeling & Baseline Results

Eight baseline configurations were evaluated using Logistic Regression, Random Forest, XGBoost, and Decision Trees, both with and without SMOTE. 

**Cross-Validation Mean Summary (Top Models):**

| Model | Strategy | AP | ROC-AUC | Recall | Precision | F1 | MCC |
|---|---|---|---|---|---|---|---|
| Random Forest | Ordinary | 0.0186 | 0.4828 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Random Forest | SMOTE | 0.0179 | 0.4753 | 0.0000 | 0.0000 | 0.0000 | -0.0010 |
| XGBoost | Ordinary | 0.0179 | 0.4592 | 0.0000 | 0.0000 | 0.0000 | -0.0248 |
| Logistic Reg. | Ordinary | 0.0148 | 0.4465 | 0.0556 | 0.0018 | 0.0035 | -0.0258 |

### Hyperparameter Tuning & Temporal Generalization
Models were tuned using `RandomizedSearchCV`. While tuning expanded the predicted probability ranges, it highlighted a severe temporal generalization issue:
*   **Tuned Logistic Regression:** Achieved a development fold AP of 0.0220, but dropped to an AP of 0.0082 and MCC of -0.0248 on the final untouched holdout.
*   **Tuned XGBoost:** Achieved a development fold AP of 0.0310, but dropped to an AP of 0.0062 and MCC of -0.0141 on the final holdout.

---

## 5. Key Findings & Limitations

Based on current evidence, **there is no production-ready model yet.** The task is highly complex, and the results should be viewed as a vital diagnostic baseline.

*   **Weak Predictive Signal:** Models demonstrate unstable discrimination of the 6-hour pre-failure state. The current feature space may be insufficient to capture mechanical degradation.
*   **Thresholding Issues:** Default classification thresholds (0.5) yield zero recall across most models, rendering them operationally useless without heavy threshold tuning.
*   **SMOTE Ineffectiveness:** Generating synthetic positive samples did not reliably improve ranking or detection.
*   **Small Event Count:** Although there are 90 warning rows, they stem from only 15 underlying failure episodes, severely limiting the model's ability to learn generalized failure patterns.
*   **Proxy Uncertainty:** Using a >24-hour STOP as a failure proxy may introduce label noise if stops occurred for non-mechanical reasons.

---

## 6. Recommended Next Steps

Rather than applying increasingly complex algorithms, future work should focus on experimental design and feature engineering:

- [ ] **Event-Level Evaluation:** Shift from row-level recall to event-level recall (e.g., "How many independent failure events were flagged at least once?").
- [ ] **Validation-Only Threshold Optimization:** Select classification thresholds based solely on validation folds targeting specific operational cost functions, never the holdout set.
- [ ] **Warning Horizon Sensitivity:** Experiment with 1h, 3h, 12h, and 24h warning horizons to find where the predictive signal is strongest.
- [ ] **Failure Duration Sensitivity:** Test >12h or >48h STOP thresholds to validate the labeling assumption.
- [ ] **Sensor Trajectory Analysis:** Plot physical sensor behavior (speed, pressure, temp) in the -24h to +24h window surrounding actual failures to guide physically-informed feature engineering.
- [ ] **External Validation:** Standardize the feature schema to test the finalized methodology on the reserved Mud Pump B dataset (5,993 observations)[cite: 1].

---

## 7. Project Structure

```text
mudPump_ml_ws/
│
├── preprocess_data/
│   ├── eval_BData.csv
│   └── train_test_AData.csv
│
├── project_files/
│   ├── data_preprocessing.ipynb
│   └── training.ipynb
│
├── models/
│   ├── ordinary_baseline_rf_model.pkl
│   └── ordinary_baseline_xgb_model.pkl
│
└── README.md