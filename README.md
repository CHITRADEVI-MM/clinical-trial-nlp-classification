# Clinical Trial Classification & Exploration Dashboard

An NLP-powered machine learning web application built with Python, scikit-learn, and Streamlit to explore clinical trial summaries and classify them across **8 disease categories**.

---

## Project Overview

This project analyzes **60,337 clinical trial summaries** across **8 disease categories**—including *Breast Cancer*, *Type 2 Diabetes*, *COVID-19*, *Anxiety*, *Chronic Obstructive Pulmonary Disease*, *Rheumatoid Arthritis*, *Glaucoma*, and *Sickle Cell Anemia*—with 16 columns and 0 duplicate rows.

It provides:
- **Exploratory Data Analysis (EDA):** Class distribution, summary word count distributions and outlier analysis, category-wise lexical diversity, and top two-word medical bigrams.
- **Model Benchmarking & Classification:** Training and comparing candidate text classifiers on TF-IDF features, selecting balanced **Logistic Regression** for final inference, and saving preprocessing/model artifacts via `joblib`.
- **Interactive Streamlit Dashboard:** Real-time disease category prediction from pasted clinical trial summaries alongside interactive EDA visualizations.

---

## Exploratory Data Analysis (EDA)

- **Class Distribution & Imbalance:** Disease categories vary substantially in trial volume (for example, *Breast Cancer* has 16,301 trials while *Sickle Cell Anemia* has 1,139), motivating stratified train-test splitting and class-balanced training weights.
- **Summary Length & Outliers:** Cleaned word counts are right-skewed (median 43 words, mean 62.5 words) with longer outlier studies reaching up to 485 words, supporting L2-normalized TF-IDF representations so longer summaries do not overpower shorter ones.
- **Lexical Diversity:** Measures unique words relative to total words per disease category (`Unique Vocabulary / Total Cleaned Words`), highlighting how repetitive standard terms are in large cohorts versus more specialized vocabulary in smaller cohorts.
- **Top Medical Bigrams:** Extracts frequent two-word medical phrases per disease (such as domain-specific clinical terms) to guide n-gram feature selection.

---

## NLP Preprocessing, Feature Engineering & Modeling

1. **Label Encoding & Stratified Split:** Encodes the 8 disease labels into integers (`0`–`7`) using `LabelEncoder` and applies an **80/20 stratified train-test split** (`random_state=42`) so class proportions remain consistent across training and test sets.
2. **TF-IDF Vectorization:** Uses `TfidfVectorizer` with:
   - `ngram_range=(1, 2)` (unigrams and bigrams)
   - `max_features=10000`
   - `sublinear_tf=True`
   - Fitted strictly on the training split to prevent data leakage.
3. **Candidate Model Comparison:** Benchmarks candidate classifiers on the exact same `X_train` and `X_test` TF-IDF matrices, recording **Test Accuracy (%)**, **Weighted F1 (%)**, **Macro F1 (%)**, and **Training Time (s)**:
   - **Multinomial Naive Bayes** (`alpha=1.0`)
   - **LinearSVC** (`C=1.0`, `class_weight="balanced"`, `random_state=42`)
   - **Logistic Regression** (`C=1.0`, `class_weight="balanced"`, `max_iter=1000`, `random_state=42`)
4. **Final Model Selection & Evaluation:**
   - **Primary Metric:** **Weighted F1-Score** is prioritized over accuracy alone to account for class imbalance while balancing precision and recall across categories; **Test Accuracy** and **Macro F1-Score** provide additional context.
   - **Why Logistic Regression:** Selected for deployment because it pairs strong, balanced performance across 10,000 L2-regularized TF-IDF features with class probability/confidence estimates, fast training, and straightforward deployment.
5. **Saved Artifacts (`joblib`):**
   - `clinical_model_lr.pkl` — Trained balanced Logistic Regression classifier
   - `tfidf_vectorizer.pkl` — Fitted TF-IDF vectorizer
   - `label_encoder.pkl` — Fitted label encoder mapping indices (`0`–`7`) back to disease names

---

## Streamlit App Structure & Usage

The dashboard includes two main views:
- **Disease Prediction:** Paste a clinical trial brief summary and click **Classify Clinical Trial** to predict its disease category using the saved vectorizer, model, and label encoder.
- **Clinical EDA:** Inspect dataset KPIs, class imbalance bar charts, word count distributions/boxplots, category-wise lexical diversity tables, and interactive medical bigram charts.

### Run Locally

```bash
pip install -r requirements.txt
streamlit run app_2.py
```

---

## Project Structure

```text
├── app_2.py                     # Streamlit web application (Prediction & Clinical EDA tabs)
├── cleaned_clinical_data.csv    # Preprocessed dataset (60,337 clinical trial summaries)
├── clinical_model_lr.pkl         # Trained balanced Logistic Regression classifier
├── tfidf_vectorizer.pkl         # Fitted TF-IDF vectorizer (unigrams + bigrams, 10,000 features)
├── label_encoder.pkl            # Fitted LabelEncoder mapping indices (0–7) to disease names
├── notebook.ipynb               # Data validation, EDA, text preprocessing, and model training
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## Tech Stack

- **Language:** Python 3
- **Data & NLP:** pandas, NumPy, NLTK (`stopwords`, `WordNetLemmatizer`), scikit-learn (`1.7.2`)
- **Visualization & UI:** Streamlit, Plotly Express, Matplotlib, Seaborn
- **Serialization:** joblib
