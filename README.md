# Flipkart CSAT Prediction

## 📋 Project Overview

This project is a **Binary Classification** machine learning model designed to predict whether Flipkart customers will be **Satisfied (CSAT ≥ 4)** or **Dissatisfied (CSAT ≤ 3)** based on customer support interaction features. The model combines both structured data (support channels, agent details, shift timing) and unstructured text data (customer remarks) using NLP techniques.

**Project Type:** Binary Classification  
**Contribution:** Individual  
**Author:** Ishank Mishra  
**Internship:** Labmentix

---

## 🎯 Problem Statement

Flipkart handles thousands of customer support requests daily spanning orders, refunds, returns, cancellations, and delivery issues. Despite having a large and active support team, there is inconsistency in service delivery and customer satisfaction.

**The core challenge** is identifying potentially dissatisfied customers **before** they submit a low CSAT rating. Once a poor rating is recorded, opportunities for proactive service recovery become limited. This project addresses this challenge by predicting dissatisfaction early based on support interaction patterns.

---

## 🎯 Business Objectives

- ✅ Predict customer satisfaction (CSAT ≥ 4) vs. dissatisfaction (CSAT ≤ 3)
- ✅ Identify operational factors contributing to customer dissatisfaction
- ✅ Evaluate impact of response time, support channel, shift timing, and agent experience on CSAT
- ✅ Improve customer support efficiency through data-driven decision-making
- ✅ Enable proactive escalation of high-risk customer support tickets
- ✅ Provide actionable insights for reducing customer churn

---

## 📊 Dataset Overview

### Data Summary
- **Dataset Size:** 85,907 records with 20 features
- **Target Variable:** CSAT Score (1-5, converted to binary: 1 = Satisfied, 0 = Dissatisfied)
- **No Duplicate Rows:** Dataset is clean with unique records
- **Memory Usage:** 13.1 MB

### Key Dataset Characteristics

| Feature | Type | Non-Null Count | Missing % | Notes |
|---------|------|----------------|-----------|-------|
| `channel_name` | Categorical | 85,907 | 0% | 3 categories: Inbound, Outcall, Chat |
| `category` | Categorical | 85,907 | 0% | 12 issue categories |
| `Sub-category` | Categorical | 85,907 | 0% | 57 subcategories (e.g., Reverse Pickup, Return Status) |
| `Customer Remarks` | Text | 28,742 | 66.5% | Unstructured customer feedback |
| `Agent Shift` | Categorical | 85,907 | 0% | Morning, Evening, Night |
| `Tenure Bucket` | Categorical | 85,907 | 0% | Agent experience: 0-30, 30-60, 60-90, >90 days |
| `Issue_reported at` | Datetime | 85,907 | 0% | Support ticket timestamp |
| `issue_responded` | Datetime | 85,907 | 0% | Response timestamp (used for response time calculation) |
| `CSAT Score` | Numerical | 85,907 | 0% | Target: 1-5 scale |
| `connected_handling_time` | Numerical | 242 | 99.7% | **Dropped** due to extreme sparsity |
| Order/Product Info | Mixed | 17,000-67,700 | 20-80% | Customer_City, Product_category, Item_price mostly missing |

### Missing Value Distribution

The highest missing values are in:
- `connected_handling_time`: 99.7% → **Removed**
- `Customer_City`, `Product_category`, `Item_price`: ~80% → **Strategic imputation applied**
- `Customer Remarks`: 66.5% → **Imputed with "No Remark" placeholder**

### Class Distribution

The CSAT score is **heavily skewed toward 5** (satisfied customers), indicating:
- **Class Imbalance Problem** requiring SMOTE or weighted models
- Binary transformation: CSAT ≥ 4 is minority class

---

## 📈 Exploratory Data Analysis

### Key Insights

1. **Support Channel Distribution:**
   - Inbound calls dominate (79.3% of tickets)
   - Outcall and Chat represent niche channels

2. **Issue Categories:**
   - **Returns** is the most common issue (51.3% of tickets)
   - Followed by Order-Related and Cancellation issues

3. **Agent Performance Factors:**
   - **Tenure Bucket:** New agents (0-30 days) handle ~25% of tickets
   - **Shift Distribution:** Morning and Evening shifts handle most volume
   - Agent experience impacts CSAT scores

4. **Response Time:**
   - Calculated from `Issue_reported at` to `issue_responded`
   - Key predictor for customer satisfaction

---

## 🔧 Data Preprocessing & Feature Engineering

### Data Cleaning Steps

1. **Dropped Features:**
   - `connected_handling_time` (99.7% missing)
   - `Unique id`, `Order_id` (identifiers, not predictive)

2. **Missing Value Imputation:**
   - `Customer Remarks` → "No Remark" placeholder for NLP processing
   - `order_date_time`, `Customer_City`, `Product_category`, `Item_price` → Domain-appropriate strategies

3. **Target Variable Creation:**
   ```python
   CSAT_binary = (CSAT_Score >= 4).astype(int)
   # 1 = Satisfied, 0 = Dissatisfied
   ```

### Feature Engineering

**Structured Features (Categorical Encoding):**
- `channel_name` → One-Hot Encoding (3 channels)
- `category` → Label Encoding (12 categories)
- `Sub-category` → Label Encoding (57 subcategories)
- `Agent Shift` → Ordinal Encoding
- `Tenure Bucket` → Ordinal Encoding (experience levels)

**Temporal Features:**
- `response_time` = Difference between `issue_responded` and `Issue_reported at` (minutes)
- Extracted from timestamps for time-based analysis

**Text Features (NLP):**
- `Customer Remarks` → TF-IDF Vectorization
- Tokenization, Lemmatization, Stopword Removal
- Combined with structured features via sparse matrix concatenation

---

## 🤖 Machine Learning Models

### Libraries & Tools

```python
# Data Processing
pandas, numpy, scikit-learn

# NLP & Text Processing
nltk, TfidfVectorizer
- Tokenization, POS Tagging, Lemmatization
- Stopword removal using NLTK corpus

# Machine Learning Models
- LogisticRegression
- RandomForestClassifier
- XGBClassifier

# Model Evaluation
accuracy_score, precision_score, recall_score, f1_score
roc_auc_score, confusion_matrix, classification_report
roc_curve, precision_recall_curve

# Hyperparameter Tuning
GridSearchCV

# Model Interpretation
SHAP (SHapley Additive exPlanations)
```

### Model Training Strategy

1. **Train-Test Split:** 80-20 stratified split
2. **Class Imbalance Handling:** SMOTE oversampling / class weights
3. **Feature Scaling:** StandardScaler for numerical features
4. **Hyperparameter Tuning:** GridSearchCV with cross-validation
5. **Model Evaluation:** ROC-AUC, F1-Score, Precision-Recall

---

## 📊 Data Statistics

### Dataset Composition
- **Total Records:** 85,907
- **Total Features:** 20 (reduced to ~15 after preprocessing)
- **Categorical Features:** 12
- **Numerical Features:** 2 (Item_price, connected_handling_time)
- **Text Features:** 1 (Customer Remarks)

### Target Variable
- **Satisfied (CSAT ≥ 4):** Majority class
- **Dissatisfied (CSAT ≤ 3):** Minority class (focus of prediction)

---

## 🎯 Expected Outcomes

1. **Predictive Model:** Achieves >80% accuracy in classifying customer satisfaction
2. **Feature Importance:** Identifies key drivers of dissatisfaction
3. **Business Impact:** Enable proactive intervention for at-risk tickets
4. **Actionable Insights:** 
   - Which support channels perform best?
   - Which agent tenure groups excel?
   - How does response time affect satisfaction?

---

## 📁 Project Structure

```
Flipkart-CSAT-Prediction/
├── README.md
├── flipkart_CSAT_prediction.ipynb    # Main analysis & modeling notebook
├── Customer_support_data.csv          # Raw dataset
└── images/                            # Visualizations & EDA plots
    └── missing_values_percentage_distribution.png
```

---

## 🚀 How to Run

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/Ishank2301/Flipkart-CSAT-Prediction.git
   cd Flipkart-CSAT-Prediction
   ```

2. **Install Dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost nltk shap
   ```

3. **Run the Notebook:**
   ```bash
   jupyter notebook flipkart_CSAT_prediction.ipynb
   ```

4. **Follow the Analysis:**
   - Section 1: Data Loading & Exploration
   - Section 2: Variable Understanding
   - Section 3: Data Preprocessing
   - Section 4: Feature Engineering & NLP
   - Section 5: Model Training & Evaluation
   - Section 6: Interpretation & Insights

---

## 💡 Key Technical Highlights

✅ **Hybrid ML Approach:** Combines categorical encoding + NLP text processing  
✅ **Imbalanced Data Handling:** SMOTE/class weights for minority class  
✅ **Comprehensive EDA:** Missing value analysis, distribution analysis  
✅ **NLP Integration:** TF-IDF vectorization on customer remarks  
✅ **Model Interpretability:** SHAP values for feature importance  
✅ **Rigorous Evaluation:** ROC-AUC, F1-Score, Confusion Matrix  

---

## 📌 Internship Details

**Organization:** Labmentix  
**Project Type:** Assigned Individual Project  
**Focus Area:** Customer Satisfaction Prediction using ML & NLP  
**Timeline:** Completed during internship period

---

## 📬 Contact & Repository

**Author:** Ishank Mishra  
**GitHub:** [Ishank2301](https://github.com/Ishank2301)  
**Repository:** [Flipkart-CSAT-Prediction](https://github.com/Ishank2301/Flipkart-CSAT-Prediction)

---

## 📜 License

This project is part of the Labmentix internship program.

---

**Last Updated:** June 2026  
**Status:** Active Development
