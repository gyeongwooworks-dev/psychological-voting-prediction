[🇰🇷 한국어](README.md)
# Psychological Tendency Prediction AI Hackathon

> Dacon | Binary Classification | Metric: AUC | **Final Score: 0.78182**

## Overview

Developed an AI model to predict individual **voting behavior (voted)** using survey-based psychological and behavioral data.

**Features used:**
- Machiavellianism survey responses (QaA ~ QtA, 20 items)
- Per-item response time indicators (QaE ~ QtE)
- Big Five personality scores (tp01 ~ tp10)
- Demographic & environmental variables (age, gender, religion, race, etc.)

## Approach

### Feature Engineering

- **Reverse coding**: Applied to explicit reverse-scored Machiavellian items (QeA, QfA, QkA, QqA, QrA) and statistically negative-correlated hidden items
- **Machiavellianism subscales**: Derived Tactics (T), Views (V), and Morality (M) subscores
- **Big Five scores**: Computed Extraversion, Agreeableness, Conscientiousness, Emotional Stability, Openness
- **Response delay statistics**: Sum, max, standard deviation, skewness
- **Interaction features**: Machiavellianism × age group, Machiavellianism × Emotional Stability

### Model Pipeline

| Model | Algorithm | Key Techniques |
|-------|-----------|----------------|
| Model 1 | VotingClassifier | RF + LGBM + GBM Soft Voting |
| Model 2 | LightGBM | Optuna hyperparameter tuning + RFE × 4 seed ensemble |
| Model 3 | Neural Network | ResidualBlock + Label Smoothing + SWA |
| **Final** | **Weighted Ensemble** | **Optuna-based optimal weight search** |

## Results

| Model | OOF AUC |
|-------|---------|
| Model 1 (Voting) | - |
| Model 2 (LGBM RFE) | - |
| Model 3 (NN) | - |
| **Final Ensemble** | **0.78182** |

## Project Structure

```
psychological-voting-prediction/
├── data/                   # Raw data (download from Dacon)
│   ├── train.csv
│   └── test.csv
├── notebooks/
│   └── final_solution.ipynb  # EDA + full model pipeline
├── src/
│   ├── preprocess.py       # Feature engineering functions
│   ├── train.py            # Model training (Model 1·2·3)
│   └── predict.py          # Ensemble weight search + submission generation
├── docs/
│   └── presentation.pptx   # Presentation slides
├── models/                 # Trained model files (gitignored)
├── outputs/figures/        # EDA visualizations
├── submission/             # Final submission file
├── requirements.txt
└── .gitignore
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place Dacon competition data in data/
#    Download from https://dacon.io

# 3. Run the full pipeline (train + predict)
cd src
python predict.py
# → generates submission/submission.csv
```

## Team

Team 1 — 이런 경우 저런 서영
