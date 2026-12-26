# 📰 Multi-Class News Article Classification Using Machine Learning

> A news classification system that sorts articles into **Business, Entertainment, Politics, Sport and Technology** using Natural Language Processing and Machine Learning.

---

## 📌 Project Overview

Organising large volumes of news by hand is slow. This project automates it with TF-IDF features and a Logistic Regression model, served through a **Streamlit** web app for single and batch predictions.

---

## 🎯 Objectives

- Classify news articles automatically
- Explore and clean the text data
- Compare five machine learning models fairly
- Provide a simple web interface that flags uncertain predictions

---

## 🗂 Dataset

The **BBC News Dataset** with 2,127 articles. After removing articles that share the same first 200 characters, **2,104** remain.

| Category | Articles |
|---|---|
| 💼 Business | 502 |
| ⚽ Sport | 502 |
| 🏛 Politics | 399 |
| 🎭 Entertainment | 365 |
| 💻 Technology | 336 |

---

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| Scikit-learn | TF-IDF, models and evaluation |
| Streamlit | Web application |
| Matplotlib | Visualisation |
| Joblib | Saving and loading the model |
| Jupyter Notebook | Exploratory data analysis |

---

## 🧠 Techniques

- **Data cleaning:** removes empty and near-duplicate articles
- **TF-IDF:** 5,000 features with English stop words removed
- **Scikit-learn Pipeline:** fits TF-IDF on training folds only, preventing data leakage
- **Stratified 5-fold cross-validation:** keeps class proportions in every fold
- **Macro-F1:** gives each category equal importance

---

## 🚀 Application Features

- 📝 Classify a single article and see the top probability
- 📂 Upload a CSV with a `text` column for batch predictions
- ❓ Shows **"unsure"** below 40% probability or when no known words are found
- 📥 Download batch results as CSV

---

## 🔍 Exploratory Data Analysis

`EDA.ipynb` covers class distribution, article lengths and the top words in each category.

---

## 📈 Model Performance

| Model | Macro-F1 | Std |
|---|---|---|
| Logistic Regression | 0.976 | 0.003 |
| Linear SVM | 0.975 | 0.008 |
| Naive Bayes | 0.970 | 0.007 |
| KNN (cosine) | 0.935 | 0.015 |
| Decision Tree | 0.798 | 0.014 |

Logistic Regression was selected for its top score and class probabilities. Linear SVM performed almost the same.