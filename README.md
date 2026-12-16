# Predicting High-Quality Portuguese White Wine Using Physicochemical Properties

**Author:** Brisa Menautt  
**Course:** DATA 201 — Final Project: Models in Practice  
**Date:** December 14, 2026  

## Prediction Question
Can physicochemical measurements (such as alcohol content, acidity, residual sugar, and sulfur dioxide levels) accurately identify high-quality white Portuguese wines (`quality >= 7`) versus average or lower-quality wines (`quality < 7`)?

## Dataset & Source
* **Source:** [UCI Machine Learning Repository — Wine Quality Dataset (`winequality-white.csv`)](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv)
* **Description:** The white wine subset contains **4,898 samples** and **11 numeric physicochemical predictors** (`fixed acidity`, `volatile acidity`, `citric acid`, `residual sugar`, `chlorides`, `free sulfur dioxide`, `total sulfur dioxide`, `density`, `pH`, `sulphates`, and `alcohol`) with zero missing values.
* **Target & Cleaning:** The original `quality` score (0–10) was converted into a binary target variable (`high_quality`: `1` = quality $\ge 7$, `0` = quality $< 7$), and the raw `quality` column was dropped to prevent data leakage. The dataset is imbalanced, with **3,838** average/low-quality wines (78.4%) and **1,060** high-quality wines (21.6%).
* **Data Splits (`random_state=0`, stratified):**
  * **Training set:** 2,938 rows (60%) — used to fit models
  * **Validation set:** 980 rows (20%) — used to tune hyperparameters and select model settings
  * **Held-out test set:** 980 rows (20%) — kept untouched until final evaluation

## Chosen Model Path & Validation Tuning
* **Model Path:** **Path B — Decision Tree Classifier** (`DecisionTreeClassifier`), compared against a **Logistic Regression** baseline (`StandardScaler` + `LogisticRegression(random_state=0)`).
* **Primary Metric:** **Recall** for the positive class (`high_quality = 1`), tracked alongside overall **Accuracy**.
* **Validation-Selected Settings:**
  1. Varying `max_depth` (`[2, 4, 8, None]`) while holding `min_samples_leaf=1` fixed showed that `max_depth=None` achieved the highest validation recall (`0.5660`), though it completely memorized the training data (`1.0000` train recall and accuracy).
  2. Holding `max_depth=None` fixed and varying `min_samples_leaf` (`[1, 5, 10, 20]`), **`min_samples_leaf=5`** (`random_state=0`) was chosen on the validation set because it substantially reduced overfitting (`0.8239` train recall) while maintaining strong validation recall (`0.5189`) and validation accuracy (`0.8153`).

## Main Finding
On the **held-out test set** (980 unseen samples), the validation-tuned **Decision Tree (`min_samples_leaf=5, random_state=0`)** achieved a **test recall of 0.5708** and **test accuracy of 0.8082**, more than doubling the Logistic Regression baseline's test recall (`0.2594`) while also improving overall test accuracy (`0.7959`). In the fitted tree (depth **17**, **221** leaves), alcohol level serves as the top decision split (`alcohol <= 10.85%`), separating lower-alcohol samples toward average/low quality and higher-alcohol samples toward branches with a greater share of high-quality wines.

## Final Model Comparison Table

| Model | Final Settings (Chosen via Validation Data) | Train Recall | Val Recall | **Held-Out Test Recall** | Train Acc | Val Acc | **Held-Out Test Acc** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Logistic Regression** | `StandardScaler` + `LogisticRegression(random_state=0)` | 0.2453 | 0.3113 | **0.2594** | 0.8012 | 0.8153 | **0.7959** |
| **Chosen: Decision Tree** | `DecisionTreeClassifier(min_samples_leaf=5, random_state=0)` | 0.8239 | 0.5189 | **0.5708** | 0.9275 | 0.8153 | **0.8082** |
