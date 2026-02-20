# 🧠 High Cardinality User ID Classification with Target Encoding

---

## 🚀 Project Overview

This project demonstrates how to handle **high-cardinality categorical features (2 lakh unique user IDs)** in a large-scale classification problem.

Dataset contains:
- 400,000 transaction records  
- 200,000 unique user_id values  
- Binary target variable: `is_fraud`

The goal was to build an efficient fraud detection model while solving the high-cardinality encoding challenge.

---

## 🚨 Problem Statement

Given:
- 4,00,000 rows  
- 2,00,000 unique user_id values  
- Binary classification task (Fraud Detection)

### 🔍 Core Challenge:

The `user_id` column had extremely high cardinality.

Traditional encoding methods were not suitable:

- ❌ One-Hot Encoding → 2 lakh new columns (memory explosion)
- ❌ Label Encoding → False ordinal relationship
- ❌ Dropping user_id → Loss of behavioral information

We needed a scalable and memory-efficient encoding strategy.

---

## 🛠 Solution Approach

To solve the high-cardinality issue, **Target Encoding** was implemented.

Concept:

Encoded_value = mean(target | user_id)

Each `user_id` was replaced with its average fraud rate computed using only the training dataset.

---

## 🛡 Data Leakage Prevention

To ensure proper model evaluation:

- Train-test split was performed first
- Target means were calculated only on training data
- Same mapping applied to test data
- Unseen users assigned global fraud rate

This prevented target leakage and ensured fair evaluation.

---

## 🔄 Workflow

1. Load dataset
2. Perform train-test split
3. Apply Target Encoding on `user_id`
4. Handle unseen categories
5. Train Random Forest model
6. Evaluate performance

---

## 🤖 Model Details

- Algorithm: Random Forest Classifier
- Encoding Strategy: Target Encoding
- Evaluation Metric: Accuracy

---

## 🏗 Project Structure

high_cardinality_feature_engineering/
│
├── data/
│   └── high_cardinality_user_dataset.csv
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── encoding.py
│   ├── model_training.py
│   └── evaluate.py
│
├── config/
│   └── config.py
│
├── main.py
└── README.md

---

## 💡 Key Learnings

- Handling high-cardinality categorical features
- Preventing dimensionality explosion
- Avoiding target leakage
- Building modular ML pipelines
- Designing scalable feature engineering solutions

---

## 🚀 Future Improvements

- Implement K-Fold Target Encoding
- Compare with Hash Encoding
- Add ROC-AUC evaluation
- Use LightGBM for faster training
- Deploy using FastAPI or Streamlit

---

## 📌 Conclusion

This project demonstrates a scalable and efficient approach to handling high-cardinality categorical data using Target Encoding while ensuring proper leakage prevention and model generalization.