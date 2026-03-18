# Instructor Effectiveness Modeling — EdTech ML Project

A machine learning project to define, measure, and predict instructor effectiveness
using learner outcome, engagement, and feedback data from an EdTech platform.

---

## 📌 Problem Statement

An EdTech platform runs the same course across multiple batches taught by different
instructors. The goal is to:
- Define what "instructor effectiveness" means using available data
- Build a scoring system to measure effectiveness
- Train an ML model to predict effectiveness tiers for new instructors

---

## 📂 Dataset

- **2000 rows** — one per course batch
- **120 unique instructors**, **25 unique courses**
- **Zero missing values** — clean dataset

| Category | Features |
|---|---|
| Learner Outcomes | `completion_rate`, `avg_score_improvement`, `avg_quiz_score`, `dropout_rate` |
| Engagement | `avg_watch_time`, `assignment_submission_rate`, `forum_activity_rate` |
| Feedback | `avg_feedback_score`, `feedback_response_rate` |

---

## 🧠 Approach

### Step 1 — Exploratory Data Analysis (EDA)
- Explored distributions, correlations, and outliers
- Key finding: `completion_rate` and `dropout_rate` are -0.95 correlated → dropped `dropout_rate` to avoid double counting

### Step 2 — Defining Instructor Effectiveness
Defined a **weighted composite score** using three pillars:

| Pillar | Weight | Features |
|---|---|---|
| Outcome | 50% | completion_rate, avg_score_improvement, avg_quiz_score |
| Engagement | 30% | avg_watch_time, assignment_submission_rate, forum_activity_rate |
| Feedback | 20% | avg_feedback_score, feedback_response_rate |

**Validated using PCA** — 91.7% agreement between human-defined and mathematically derived tiers confirms the formula is not arbitrary.

### Step 3 — Aggregation
- Aggregated 2000 batch rows → 120 instructor rows using **mean aggregation**
- Every instructor has minimum 7 batches — mean is stable and reliable

### Step 4 — ML Model
Trained two models:
- **Logistic Regression** — 91.7% accuracy ✅
- **Random Forest** — 91.7% accuracy ✅

Both models achieve equal accuracy. Logistic Regression selected as final model for interpretability.

### Step 5 — Evaluation
- Perfectly balanced classes — 40 Low / 40 Medium / 40 High
- No SMOTE or class weighting needed
- F1 Score used as primary metric

### Step 6 — Interpretation
Top features driving instructor effectiveness:

| Rank | Feature | Importance |
|---|---|---|
| 1 | completion_rate | 0.265 |
| 2 | avg_score_improvement | 0.196 |
| 3 | feedback_response_rate | 0.169 |
| 4 | avg_quiz_score | 0.150 |

---

## 📊 Results

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | 91.7% | 91.3% |
| Random Forest | 91.7% | 91.7% |

**PCA Validation: 91.7% agreement** between weighted score tiers and PCA-derived tiers.

---

## 🛠️ Tech Stack

```
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
```

---

## 📁 Files

```
├── Instructor_Effectiveness_Modeling.ipynb   ← Main notebook
├── Accredian.csv                             ← Dataset
├── requirements.txt                          ← Dependencies
└── README.md                                 ← This file
```

---

## ▶️ How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Open notebook
jupyter notebook Instructor_Effectiveness_Modeling.ipynb
```

---

## 👤 Author

**Ranjith Ramishetty**
- Email: r.ranjithpandu@gmail.com
- LinkedIn: Ranjith Ramisetty
- Location: Hyderabad, Telangana, India