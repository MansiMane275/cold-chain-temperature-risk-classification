# Cold Chain Transportation Temperature Risk Classification

## Project Overview

This project uses Machine Learning classification techniques to identify temperature-related risks in cold-chain strawberry transportation.

The primary objective is to classify transportation conditions into three risk categories: Normal (R0), Warning (R1), and Severe Risk (R2), using temperature sensor data.

A Decision Tree Classifier is used as the primary model, supported by model comparison, hyperparameter tuning, and performance evaluation.

## Project Objectives

- Analyze cold-chain transportation temperature data.
- Identify temperature-related risk patterns.
- Classify transportation conditions into three risk levels.
- Compare multiple machine learning classification algorithms.
- Improve model performance through hyperparameter tuning.
- Evaluate model performance using classification metrics.

## Dataset Information

**Dataset:** Cold-Chain Transportation Strawberry Dataset

**Source:** [Hugging Face – Cold Chain Dataset](https://huggingface.co/datasets/Professor29/Cold-Chain-Transportation-Strawberry)

- Approximately 100,786 processed sensor windows.
- Six strawberry shipments.
- Nine temperature sensor positions.
- 60-minute processed observation windows.
- Target variable: `risk_level`

### Target Classes

| Class | Risk Category |
|---|---|
| R0 | Normal |
| R1 | Warning |
| R2 | Severe Risk |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib

## Machine Learning Algorithms

The following classification algorithms are compared:

1. Decision Tree Classifier
2. K-Nearest Neighbors (KNN)
3. Support Vector Classifier (SVC)
4. Random Forest Classifier
5. Gaussian Naive Bayes
6. Logistic Regression

**Primary Algorithm:** Decision Tree Classifier

## Project Workflow

1. Dataset Collection and Loading
2. Data Cleaning and Quality Checks
3. Exploratory Data Analysis (EDA)
4. Data Preprocessing
5. Missing Value Imputation
6. Feature Scaling
7. Categorical Encoding
8. Shipment-Based Train-Test Splitting
9. Model Building and Comparison
10. Group K-Fold Cross-Validation
11. Hyperparameter Tuning using Grid Search and Randomized Search
12. Model Evaluation
13. Decision Tree Visualization
14. Feature Importance Analysis
15. Model Saving and Prediction

## Model Evaluation Techniques

The models are evaluated using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve
- AUC Score
- Macro ROC-AUC

Shipment-aware validation is used to reduce data leakage between overlapping windows belonging to the same shipment.

## Visualizations

The project includes:

- Risk Category Distribution
- Temperature Distribution Across Sensor Positions
- Correlation Heatmap
- Confusion Matrix
- Multiclass ROC Curve
- Decision Tree Visualization
- Feature Importance Graph

## Project Outputs

The notebook generates the following saved files:

- `cold_chain_risk_decision_tree.joblib` – Trained machine learning pipeline.
- `model_comparison.csv` – Comparison of classification algorithms.
- `final_metrics.csv` – Final model evaluation metrics.
- `classification_report.csv` – Detailed classification performance.

## How to Run the Project

**1. Clone the repository**

```bash
git clone https://github.com/MansiMane275/cold-chain-temperature-risk-classification.git
```

**2. Install dependencies**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy pyarrow huggingface_hub joblib
```

**3. Open the Jupyter Notebook**

Open the project notebook in Jupyter Notebook or Google Colab.

**4. Execute the notebook**

Run all cells sequentially. The dataset is downloaded automatically from Hugging Face.

## Future Scope

- Develop a real-time temperature monitoring system.
- Integrate IoT-based temperature sensors.
- Build a Streamlit dashboard for risk monitoring.
- Expand the dataset with more shipments and transportation conditions.
- Validate the approach using product-specific operational temperature limits.

## Conclusion

This project demonstrates an end-to-end Machine Learning classification workflow for cold-chain transportation temperature risk assessment.

By implementing Decision Tree Classification and comparing multiple machine learning algorithms, the project explores how sensor data can support the identification of temperature-related transportation risks.

The project combines data preprocessing, exploratory analysis, model development, cross-validation, hyperparameter optimization, and performance evaluation.

**Note:** The dataset uses strawberry-specific, research-defined risk labels. The model is a portfolio and research prototype, not a certified pharmaceutical or food-safety compliance system.

---

**Author:** Mansi Mane

**Domain:** Data Science | Machine Learning | Classification
