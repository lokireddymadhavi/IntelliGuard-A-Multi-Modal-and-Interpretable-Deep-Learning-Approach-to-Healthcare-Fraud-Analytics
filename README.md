# Medical Insurance Fraud Detection Using Machine Learning and Deep Learning

## Project Overview

Medical insurance fraud is a major challenge in the healthcare and insurance industries, resulting in significant financial losses. Identifying fraudulent insurance claims accurately is essential for improving claim verification and reducing unnecessary expenses.

This project develops a **Medical Insurance Fraud Detection System** using Big Data Analytics, Machine Learning, and Deep Learning techniques to identify potentially fraudulent medical insurance claims.

The system analyzes patient information, insurance claim details, healthcare provider information, medical procedures, financial attributes, and historical claim patterns to classify claims as fraudulent or genuine.

The project also incorporates feature engineering, hybrid oversampling and undersampling, and Explainable AI techniques to improve fraud detection and understand model predictions.

## Objectives

- Detect fraudulent and genuine medical insurance claims.
- Analyze patient, provider, medical, and financial information.
- Perform data preprocessing and feature engineering using PySpark.
- Handle imbalanced datasets using hybrid sampling techniques.
- Compare multiple Machine Learning and Deep Learning models.
- Evaluate model performance using classification metrics.
- Apply Explainable AI using LIME to understand individual predictions.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Big Data Processing | Apache Spark, PySpark |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Explainable AI | LIME |
| Development Environment | Google Colab / Jupyter Notebook |

##  Dataset Description

The project uses a medical insurance fraud dataset containing **20,100 records and 30 columns**.

The dataset includes the following categories:

1. **Patient Information:** Patient ID, age, gender, city, and state.
2. **Insurance Information:** Policy number, claim ID, and policy expiration date.
3. **Financial Information:** Claim amount, deductible amount, and co-payment amount.
4. **Healthcare Provider Information:** Hospital ID, provider type, and provider specialty.
5. **Medical Information:** Diagnosis code, procedure code, admission type, discharge type, and length of stay.
6. **Claim History:** Previous claims by patients and healthcare providers.
7. **Geographical Information:** Distance between patient and healthcare provider.
8. **Target Variable:** `Is_Fraudulent` – identifies whether a claim is fraudulent or genuine.

### Target Distribution

- Genuine Claims: 15,089
- Fraudulent Claims: 5,011

##  Project Workflow

### 1. Data Loading and Preprocessing
- Load the medical insurance dataset using PySpark.
- Inspect dataset structure and data types.
- Analyze missing values and descriptive statistics.
- Examine the distribution of fraudulent and genuine claims.

### 2. Exploratory Data Analysis (EDA)

Perform visual analysis to understand:
- Fraudulent vs. genuine claim distribution.
- Claim amount distribution.
- Patient age vs. claim amount.
- Fraud rates across provider types.
- Fraud patterns across admission and service types.
- Correlation between numerical features.

### 3. Feature Engineering

Create additional features to capture useful claim patterns:

- `Days_Between_Service_Claim`
- `Days_To_Policy_Expiry`
- `Claim_To_Deductible_Ratio`
- `Claim_Per_Day`
- `Age_Group`
- `Distance_Bucket`
- `Claim_Month`
- `Claim_Weekday`
- `Avg_Procedures_Per_Day`

These features help represent temporal, financial, demographic, and geographical characteristics of insurance claims.

### 4. Categorical Encoding

- StringIndexer for categorical feature indexing.
- OneHotEncoder for categorical feature representation.
- VectorAssembler to combine numerical and encoded features.

### 5. Handling Class Imbalance

The dataset contains more genuine claims than fraudulent claims.

A hybrid sampling strategy is implemented:
- Oversampling the minority fraudulent class.
- Undersampling the majority genuine class.

The training dataset is balanced to improve the model's ability to identify fraudulent claims.

### 6. Model Development

Four different models are implemented and evaluated.

**Random Forest**
- Provides a Machine Learning baseline.
- Uses multiple decision trees for classification.
- Identifies patterns associated with fraudulent claims.

**Deep & Cross Network V2 (DCN v2)**
- Learns complex feature interactions.
- Combines cross-network and deep-network representations.
- Captures relationships between patient, provider, and financial features.

**SAINT (Self-Attention and Intersample Transformer)**
- Applies attention-based learning to tabular data.
- Learns relationships within the input feature representation.
- Supports fraud classification using transformer-based architecture.

**AutoInt (Automatic Feature Interaction Network)**
- Uses multi-head attention mechanisms.
- Learns interactions between different input features.
- Helps identify complex relationships associated with fraudulent claims.

### 7. Explainable AI Using LIME

LIME (Local Interpretable Model-Agnostic Explanations) is incorporated to explain individual Random Forest predictions.

It helps understand:
- Which features influenced a particular prediction.
- Why a claim was classified as fraudulent or genuine.
- The contribution of individual features to a model decision.

## Model Performance Comparison

The following results are obtained from the notebook's evaluation outputs.

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Random Forest | 82.38% | 0.8540 |
| DCN v2 | 80.67% | 0.8299 |
| SAINT | 77.74% | 0.8061 |
| AutoInt | 80.62% | 0.8032 |

**Best Accuracy:** Random Forest – 82.38%

Random Forest achieved the highest accuracy among the four evaluated models in this experiment.

##  Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

These metrics help evaluate classification performance, particularly the ability to identify fraudulent claims.


## 🔮 Future Enhancements

- Develop a real-time medical insurance fraud detection application.
- Integrate advanced ensemble learning techniques.
- Improve fraud detection recall and reduce false negatives.
- Explore graph-based learning to identify suspicious relationships between patients and healthcare providers.
- Develop an interactive fraud analytics dashboard.
- Integrate explainability techniques across all evaluated models.



**Keywords:** Medical Insurance Fraud Detection, Big Data Analytics, PySpark, Random Forest, DCN v2, SAINT, AutoInt, Deep Learning, LIME, Explainable AI, Healthcare Analytics.
