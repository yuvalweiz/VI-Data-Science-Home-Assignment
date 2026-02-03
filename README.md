# WellCo Churn Prevention - Risk-Weighted Uplift Modeling

## Overview
This repository contains an end-to-end solution for WellCo's member churn prevention using **Risk-Weighted Uplift Modeling**. The approach combines baseline churn risk with treatment responsiveness to identify the optimal members for outreach intervention.

## Key Innovation: Risk-Weighted Uplift

Traditional uplift models predict treatment effect alone. Our approach multiplies **churn risk** by **treatment effect**:

```
Risk-Weighted Uplift = P(Churn|No Outreach) × [P(Churn|No Outreach) - P(Churn|Outreach)]
                     = Churn Risk × Treatment Effect
```

This ensures we target members who are:
1. **High risk** of churning (need intervention)
2. **Responsive** to outreach (intervention works)

## Methodology

### 1. Data Processing
- Merges `web_visits.csv`, `app_usage.csv`, and `claims.csv` into member-level features
- Extracts domain-specific signals:
  - **Clinical Risk**: Comorbidity score from ICD-10 codes (E11.9, I10, Z71.3)
  - **Engagement**: Health content ratio, app recency, session frequency
  - **Behavioral**: RFM scores, content diversity, interaction patterns

### 2. Model Architecture
**CatBoost T-Learner** with risk-weighted uplift scoring:
- **Control Model**: Trained on members without outreach → Predicts baseline churn risk
- **Treatment Model**: Trained on members with outreach → Predicts churn with intervention
- **Uplift Score**: Risk-weighted difference prioritizes high-risk, high-response members

### 3. Evaluation Framework

#### K-Fold Stratified Cross-Validation (5-fold)
- Maintains churn outcome distribution across folds
- Preserves treatment balance
- Reports mean ± std of Qini score and ROI metrics

#### ROI-Based Optimization
**Cost Parameters** (Conservative Estimates):
- Secretary hourly wage: $15/hour
- Average call duration: 8 minutes
- **Cost per outreach: $2.00**

**Member Value**:
- Monthly subscription: ~$50
- Average lifetime: 24 months
- **Customer Lifetime Value (CLV): $1,200**

**Profit Calculation**:
```
Profit = (Prevented Churns × $1,200) - (n × $2)
```

Optimal outreach size 'n' maximizes net profit.

## Setup & Usage

### Prerequisites
```bash
conda activate my_env  # Or your environment
pip install -r requirements.txt
```

### Running the Complete Pipeline

#### Step 1: Train and Evaluate with K-Fold CV
```bash
cd notebooks
python final_evaluation.py
```

**Outputs**:
- `results/cv_fold_details.csv` - K-fold cross-validation results
- `results/roi_curve_data.csv` - ROI optimization data
- `results/roi_optimization.png` - ROI visualization
- `models/final_catboost_risk_weighted.pkl` - Trained model

#### Step 2: Generate Test Set Predictions
```bash
python generate_test_predictions.py
```

**Outputs**:
- `results/test_predictions_full.csv` - All test members with scores
- `results/test_predictions_top_n.csv` - Top N for submission (ranked list)

### Configuration
Edit `configs/config.yaml` to adjust:
- `random_seed`: Reproducibility
- Model hyperparameters
- Feature engineering parameters

## Results Interpretation

### Validation Metrics
- **Qini Score**: Measures uplift model quality (higher = better targeting)
- **Optimal n**: Outreach size that maximizes profit
- **ROI %**: Return on investment at optimal n
- **Prevented Churns**: Expected members saved from churning

### Output Files

**test_predictions_top_n.csv** (Submission File):
| Column | Description |
|--------|-------------|
| `member_id` | Member identifier |
| `risk_weighted_uplift_score` | Prioritization score (higher = better target) |
| `rank` | Ranking (1 = highest priority) |

## Project Structure
```
├── configs/
│   └── config.yaml              # Pipeline configuration
├── data/
│   ├── train/                   # Training data
│   └── test/                    # Test data
├── notebooks/
│   ├── final_evaluation.py      # K-fold CV + ROI optimization
│   ├── generate_test_predictions.py  # Test set predictions
│   └── Modeling.ipynb           # Exploratory analysis
├── src/
│   ├── data_loader.py           # Data loading utilities
│   ├── preprocessing.py         # Feature engineering
│   ├── modeling.py              # Uplift models (risk-weighted)
│   └── evaluation.py            # ROI calculation, K-fold CV
├── models/                      # Saved models
├── results/                     # Output predictions and visualizations
├── requirements.txt
└── README.md
```

## Key Features

### Advanced Feature Engineering
- **Cardiometabolic Risk**: ICD-10 based comorbidity scoring
- **Content Engagement**: Health vs. non-health content ratio
- **Behavioral Patterns**: RFM (Recency, Frequency, Monetary) scores
- **Interaction Terms**: Clinical risk × engagement metrics

### Model Validation
- 5-fold stratified cross-validation
- Treatment balance preservation
- Qini coefficient for uplift quality
- ROI-based optimal n selection

### Business Impact
- Realistic cost modeling ($2/call)
- Conservative CLV estimates ($1,200)
- Profit-maximizing outreach strategy
- Expected ROI reporting

## Technical Highlights
- GPU-accelerated CatBoost training
- Risk-weighted uplift scoring
- Stratified K-fold cross-validation
- Cost-benefit analysis with realistic parameters
- Reproducible pipeline with configuration management

## Next Steps
1. Review `results/test_predictions_top_n.csv`
2. Validate optimal n aligns with business constraints
3. Create executive presentation
4. Submit to WellCo

## Contact
For questions about the methodology or implementation, please refer to the code documentation in `src/` modules.

