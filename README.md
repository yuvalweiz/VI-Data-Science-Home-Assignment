# WellCo Churn Prediction & Outreach Optimization

## Overview
This repository contains a reproducible pipeline to predict member churn and identify the optimal list of members for outreach.
The solution uses **Causal Uplift Modeling** (T-Learner) to estimate the *incremental benefit* of outreach, ensuring resources are targeted where they have the most impact (Persuadables) rather than on lost causes or sure things.

## Key Features
- **Reproducible Pipeline**: Configuration-driven end-to-end execution.
- **Uplift Modeling**: Uses CatBoost T-Learner to separate treatment effects from baseline risk.
- **Profit Optimization**: Determines optimal outreach size 'n' based on profit sensitivity curves.
- **Domain-Specific Features**:
    - `health_content_ratio`: Engagement with high-value content (Nutrition, Fitness, Medical).
    - `comorbidity_score`: Weighted index of chronic conditions (Diabetes, Hypertension).
    - `interaction_risk`: Interaction between clinical risk and digital recency.

## Setup & Usage

### Prerequisites
```bash
pip install -r requirements.txt
```

### Running the Pipeline
Run the full end-to-end pipeline (Preprocessing -> Training -> Evaluation -> Prediction):
```bash
python main.py --config configs/config.yaml
```

### Configuration
Edit `configs/config.yaml` to adjust parameters:
- `cost_per_outreach`: Marginal cost of contacting a member.
- `model_type`: `catboost_t_learner` (default) or `logistic_s_learner` (baseline).

## Methodology

### 1. Data Processing
We merge `web_visits.csv`, `app_usage.csv`, and `claims.csv` into a member-level feature set.
Feature extraction focuses on **aggregated behavioral signals** rather than sparse raw events:
- **Recency**: Days since last digital interaction.
- **Intensity**: Total app sessions, unique medical conditions.
- **Intent**: Ratio of health-related page views.

### 2. Modeling Strategy
We employ a **T-Learner** approach:
- **Model Control**: Trained on members who received NO outreach.
- **Model Treated**: Trained on members who received outreach.
- **Uplift Score**: `Prob(Churn | No Outreach) - Prob(Churn | Outreach)`.
- *Algorithm*: CatBoost Classifier (Robust to categorical features and non-linearities).

### 3. Advanced Uplift Experiments
We implemented additional methods to improve ranking quality:
- **X-Learner**: Meta-learner for heterogeneous treatment effects.
- **Class Transformation**: Single-model approach optimizing for `P(Z=1)`.
- **Propensity Weighting**: Inverse probability weighting to correct selection bias.
*Note: Class Transformation yielded the best Qini score in our experiments.*

### 3. Evaluation
- **Qini Coefficient**: Measures the area between the uplift curve and the random line.
- **Profit Sensitivity**: We simulate Net Profit across different outreach costs ($5-$30) to recommend a robust 'n'.

## Results
- **Deliverables**:
    - `output/submission.csv`: Ranked list of members by Uplift Score.
    - `output/profit_sensitivity.png`: Visualization of optimal outreach size.

## Project Structure
```
├── configs/           # Configuration files
├── data/              # Train/Test datasets
├── notebooks/         # Exploratory analysis
├── output/            # Generated artifacts
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   └── main.py
├── requirements.txt
└── README.md
```
