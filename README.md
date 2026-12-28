<p align="center">
  <img src="docs/banner.svg" alt="Email Spam Detection — Cyber-Shield NLP Classifier Banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Accuracy-98.65%25-10b981?style=for-the-badge" alt="Accuracy 98.65%" />
  <img src="https://img.shields.io/badge/ROC--AUC-98.46%25-38bdf8?style=for-the-badge" alt="ROC-AUC 98.46%" />
  <img src="https://img.shields.io/badge/F1--Score-95.21%25-a78bfa?style=for-the-badge" alt="F1-Score 95.21%" />
  <img src="https://img.shields.io/badge/scikit--learn-NLP-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge" alt="MIT License" />
  </a>
</p>

<h3 align="center">
  Supervised NLP classification pipeline for separating spam from legitimate messages,<br/>
  benchmarking Naive Bayes, XGBoost, Voting Ensembles, and class-imbalance resampling strategies.
</h3>

<p align="center">
  <a href="#nlp-classification-pipeline">Pipeline</a> ·
  <a href="#dataset-profile">Dataset</a> ·
  <a href="#model-benchmarks">Benchmarks</a> ·
  <a href="#interactive-app--artifacts">App &amp; Artifacts</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

---

## Overview

**Email Spam Detection** implements a complete text-classification workflow over the **UCI SMS Spam Collection Dataset** (`Data/spam.csv`). Inside `spam_email_project.ipynb`, messages are deduplicated, tokenized with NLTK for structural EDA, vectorized into bag-of-words representations, and systematically benchmarked across **three sampling regimes** (Original Imbalanced, **SMOTE** oversampling, and **RandomUnderSampler**) and **three classifier families** (**Bernoulli Naive Bayes**, **XGBoost**, and a weighted **VotingClassifier**).

The repository also includes a pre-serialized `TfidfVectorizer + MultinomialNB` scikit-learn pipeline (`Model/spam_classifier.pkl`) and a lightweight **Streamlit** demo interface (`spam.py`) for interactive message testing.

---

## NLP Classification Pipeline

```mermaid
flowchart LR
    A["Data/spam.csv<br/>5,572 Raw Messages"] --> B["Deduplication &amp; Encoding<br/>5,169 Unique Messages<br/>(Ham=0, Spam=1)"]
    B --> C["NLTK Text EDA<br/>Sentence · Word · Char Stats"]
    C --> D["CountVectorizer<br/>Bag-of-Words Matrix"]
    D --> E["80/20 Train-Test Split<br/>4,135 Train / 1,034 Test"]
    E --> F{"Resampling Strategy"}
    F --> G["Original Imbalanced"]
    F --> H["SMOTE Oversampling"]
    F --> I["RandomUnderSampler"]
    G & H & I --> J["GridSearchCV &amp; Models<br/>BernoulliNB · XGBoost · Voting"]
    J --> K["Best Model<br/>BernoulliNB + RUS<br/>98.65% Acc · 98.46% AUC"]
```

---

## Dataset Profile

Source: **UCI Machine Learning Repository — SMS Spam Collection** (`Data/spam.csv`, `ISO-8859-1` encoded).

| Split / Metric | Total Messages | Ham (`0`) | Spam (`1`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Raw Dataset** | 5,572 | 4,825 (`86.6%`) | 747 (`13.4%`) | Contains 403 duplicate rows |
| **After Deduplication** | **5,169** | **4,516 (`87.4%`)** | **653 (`12.6%`)** | Unique messages retained |
| **Held-Out Test Split (20%)** | **1,034** | **885 (`85.6%`)** | **149 (`14.4%`)** | `random_state=0`, identical across all experiments |

---

## Model Benchmarks

All experiments below were evaluated on the same **1,034 held-out test messages** (885 ham, 149 spam) inside `spam_email_project.ipynb` after screening candidate baselines with `LazyClassifier` and tuning with 5-fold `GridSearchCV`.

| Model &amp; Resampling Strategy | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BernoulliNB (`alpha=0.1`) + RandomUnderSampler** | **`98.65%`** | **`97.20%`** | **`93.29%`** | **`95.21%`** | **`98.46%`** |
| VotingClassifier (`DT + BernoulliNB + RF`, `[2,2,4]`) + RandomUnderSampler | `98.45%` | `97.84%` | `91.28%` | `94.44%` | — |
| BernoulliNB (`alpha=0.001`) — Original Split | `98.26%` | `97.12%` | `90.60%` | `93.75%` | `98.25%` |
| XGBClassifier — Original Split | `97.87%` | `97.04%` | `87.92%` | `92.25%` | `98.16%` |
| BernoulliNB (`alpha=0.1`) + SMOTE | `97.20%` | `90.54%` | `89.93%` | `90.24%` | `96.75%` |
| VotingClassifier (`DT + BernoulliNB + RF`, `[2,2,4]`) — Original Split | `97.20%` | `100.00%` | `80.54%` | `89.22%` | — |
| XGBClassifier + RandomUnderSampler | `94.78%` | `77.14%` | `90.60%` | `83.33%` | `97.71%` |
| VotingClassifier (`DT + BernoulliNB + RF`, `[2,2,4]`) + SMOTE | `93.81%` | `76.07%` | `83.22%` | `79.49%` | — |
| XGBClassifier + SMOTE | `91.01%` | `64.14%` | `85.23%` | `73.20%` | `95.10%` |

### Key Takeaways

- **Bernoulli Naive Bayes + RandomUnderSampler** delivered the strongest overall trade-off across every key metric (`98.65%` accuracy, `95.21%` F1, `98.46%` ROC-AUC), lifting spam recall from `90.60%` to `93.29%` without sacrificing precision (`97.20%`).
- **SMOTE on high-dimensional bag-of-words vectors** degraded precision across all models (especially tree-based XGBoost, dropping precision from `97.04%` to `64.14%`), whereas **RandomUnderSampler** preserved sharp linear/probabilistic decision boundaries.

---

## Interactive App & Artifacts

| Asset | Implementation Details |
| :--- | :--- |
| **`spam_email_project.ipynb`** | Complete 88-cell experimentation notebook: EDA, NLTK tokenization stats, `CountVectorizer`, `LazyClassifier`, 5-fold `GridSearchCV`, SMOTE vs. RandomUnderSampler comparisons, ROC curves, and confusion matrices. |
| **`Model/spam_classifier.pkl`** | Pre-serialized scikit-learn `Pipeline` combining `TfidfVectorizer(stop_words='english')` → `MultinomialNB()`, loadable directly via `joblib.load`. |
| **`spam.py`** | Lightweight Streamlit web interface (`CountVectorizer(stop_words='english')` + `MultinomialNB`) for real-time single-message classification as **SPAM** or **NOT SPAM**. |

---

## Project Structure

```text
Email_Spam_Detection/
├── Data/
│   └── spam.csv                   # UCI SMS Spam Collection (5,572 messages)
├── Model/
│   └── spam_classifier.pkl        # Serialized TfidfVectorizer + MultinomialNB pipeline
├── docs/
│   └── banner.svg                 # Animated hero banner
├── spam_email_project.ipynb       # Full NLP benchmark & imbalance-study notebook
├── spam.py                        # Streamlit interactive message classifier
├── LICENSE                        # MIT License
└── README.md
```

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/MohameedAlaa/Email_Spam_Detection.git
cd Email_Spam_Detection
```

### 2. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk lazypredict xgboost imbalanced-learn streamlit joblib
```

### 3. Run the Experiment Notebook

```bash
jupyter notebook spam_email_project.ipynb
```

### 4. Run the Streamlit Classifier or Load the Saved Pipeline

> [!NOTE]
> Both `spam.py` and cell 3 of `spam_email_project.ipynb` reference a local development file path for `spam.csv`. Update that path to `"Data/spam.csv"` before running locally on another machine, or load `Model/spam_classifier.pkl` directly as shown below.

```bash
# Launch the Streamlit UI (after pointing spam.py to Data/spam.csv)
streamlit run spam.py
```

```python
import joblib

pipeline = joblib.load("Model/spam_classifier.pkl")
print(pipeline.predict(["Congratulations! You won a free prize — click now to claim."]))
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details.
