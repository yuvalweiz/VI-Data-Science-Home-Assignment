# Risk-Weighted Uplift Modeling with ROI Optimization
# WellCo Churn Prevention - Final Evaluation

import pandas as pd
import numpy as np
import yaml
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('.'))

from src.data_loader import DataLoader
from src.preprocessing import FeatureEngineer
from src.modeling import UpliftModel
from src.evaluation import Evaluator
from sklearn.model_selection import train_test_split

# Load Config
with open('../configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

config['data_dir'] = '../data/train'
config['test_data_dir'] = '../data/test'

print("="*80)
print("WELLCO CHURN PREVENTION - RISK-WEIGHTED UPLIFT MODELING")
print("="*80)

# ============================================================================
# PART 1: DATA LOADING & FEATURE ENGINEERING
# ============================================================================

print("\n[1/5] Loading and preprocessing data...")
loader = DataLoader(config['data_dir'])
engineer = FeatureEngineer(config)

raw_data = loader.load_data(mode='train')
df_full = engineer.preprocess(raw_data, mode='train')

print(f"✓ Feature Matrix Shape: {df_full.shape}")
print(f"✓ Churn Rate: {df_full['churn'].mean():.1%}")
print(f"✓ Treatment Rate: {df_full['outreach'].mean():.1%}")

# ============================================================================
# PART 2: PREPARE DATA FOR MODELING
# ============================================================================

print("\n[2/5] Preparing data for uplift modeling...")

# Drop non-feature columns
drop_cols = ['member_id', 'churn', 'outreach', 'signup_date']
X = df_full.drop(columns=drop_cols, errors='ignore')
y = df_full['churn']
t = df_full['outreach']

# Train/Val split (stratified)
X_train, X_val, y_train, y_val, t_train, t_val = train_test_split(
    X, y, t, test_size=0.2, random_state=config['random_seed'], stratify=y
)

print(f"✓ Training set: {len(X_train)} samples")
print(f"✓ Validation set: {len(X_val)} samples")
print(f"✓ Features: {X_train.shape[1]}")

# ============================================================================
# PART 3: K-FOLD CROSS-VALIDATION WITH RISK-WEIGHTED UPLIFT
# ============================================================================

print("\n[3/5] Running 5-Fold Stratified Cross-Validation...")
print("Training CatBoost T-Learner with risk-weighted uplift scoring...")

evaluator = Evaluator()
model = UpliftModel(model_type='catboost_t_learner', random_state=42)

# Perform K-fold CV
cv_results = evaluator.cross_validate_uplift(
    model, X_train, y_train, t_train, 
    cv=5, 
    use_risk_weighted=True
)

print("\n" + "="*80)
print("CROSS-VALIDATION RESULTS (5-Fold Stratified)")
print("="*80)
print(f"Mean Qini Score:        {cv_results['mean_qini']:.4f} ± {cv_results['std_qini']:.4f}")
print(f"Mean Optimal n:         {cv_results['mean_optimal_n']:.0f}")
print(f"Mean Max Profit:        ${cv_results['mean_max_profit']:.2f}")
print(f"Mean ROI:               {cv_results['mean_roi_percent']:.1f}%")
print("="*80)

# Display fold details
print("\nFold-by-Fold Breakdown:")
print(cv_results['fold_details'].to_string(index=False))

# ============================================================================
# PART 4: TRAIN FINAL MODEL & EVALUATE ON VALIDATION SET
# ============================================================================

print("\n[4/5] Training final model on full training set...")

# Train on full training set
final_model = UpliftModel(model_type='catboost_t_learner', random_state=42)
final_model.fit(X_train, y_train, t_train)

# Predict risk-weighted uplift on validation set
uplift_scores_val = final_model.predict_uplift_risk_weighted(X_val)

print(f"✓ Model trained successfully")
print(f"✓ Mean risk-weighted uplift: {uplift_scores_val.mean():.4f}")
print(f"✓ Std risk-weighted uplift: {uplift_scores_val.std():.4f}")

# Calculate Qini score
qini_val = evaluator.calculate_qini(y_val, uplift_scores_val, t_val)
print(f"✓ Validation Qini Score: {qini_val:.4f}")

# ============================================================================
# PART 5: ROI OPTIMIZATION - FIND OPTIMAL OUTREACH SIZE
# ============================================================================

print("\n[5/5] Finding optimal outreach size 'n'...")
print("\nCost Parameters:")
print("  - Secretary wage: $15/hour")
print("  - Call duration: 8 minutes")
print("  - Cost per call: $2.00")
print("\nMember Value:")
print("  - Monthly subscription: $50")
print("  - Average lifetime: 24 months")
print("  - Customer Lifetime Value (CLV): $1,200")

# Find optimal n
optimal_n, roi_df = evaluator.find_optimal_n(
    uplift_scores_val, y_val, t_val,
    cost_per_call=2.0,
    CLV=1200,
    step=50
)

# Get metrics at optimal n
optimal_metrics = roi_df[roi_df['n'] == optimal_n].iloc[0]

print("\n" + "="*80)
print("ROI OPTIMIZATION RESULTS")
print("="*80)
print(f"Optimal Outreach Size (n):    {optimal_n}")
print(f"Expected Prevented Churns:    {optimal_metrics['prevented_churns']:.1f}")
print(f"Total Revenue:                ${optimal_metrics['revenue']:.2f}")
print(f"Total Cost:                   ${optimal_metrics['cost']:.2f}")
print(f"Net Profit:                   ${optimal_metrics['profit']:.2f}")
print(f"ROI:                          {optimal_metrics['roi_percent']:.1f}%")
print("="*80)

# ============================================================================
# VISUALIZATION: ROI CURVES
# ============================================================================

print("\nGenerating ROI visualization...")
evaluator.plot_roi_curve(roi_df, save_path='../results/roi_optimization.png')
print("✓ Saved to: results/roi_optimization.png")

# ============================================================================
# VALIDATION: CHECK RISK-WEIGHTED UPLIFT COMPONENTS
# ============================================================================

print("\n" + "="*80)
print("RISK-WEIGHTED UPLIFT VALIDATION")
print("="*80)

# Get component predictions
p0_val = final_model.models['control'].predict_proba(X_val)[:, 1]
p1_val = final_model.models['treatment'].predict_proba(X_val)[:, 1]
treatment_effect_val = p0_val - p1_val

# Create analysis DataFrame
analysis_df = pd.DataFrame({
    'churn_risk': p0_val,
    'treatment_effect': treatment_effect_val,
    'risk_weighted_uplift': uplift_scores_val,
    'actual_treatment': t_val.values,
    'actual_churn': y_val.values
})

# Segment by risk-weighted uplift quartiles
analysis_df['uplift_quartile'] = pd.qcut(
    uplift_scores_val, q=4, 
    labels=['Q1_Low', 'Q2', 'Q3', 'Q4_High']
)

# Analyze by quartile
quartile_analysis = analysis_df.groupby('uplift_quartile').agg({
    'churn_risk': 'mean',
    'treatment_effect': 'mean',
    'risk_weighted_uplift': 'mean'
}).round(4)

print("\nRisk-Weighted Uplift by Quartile:")
print(quartile_analysis)

# Check observed uplift in top quartile
top_quartile = analysis_df[analysis_df['uplift_quartile'] == 'Q4_High']
control_churn_top = top_quartile[top_quartile['actual_treatment'] == 0]['actual_churn'].mean()
treated_churn_top = top_quartile[top_quartile['actual_treatment'] == 1]['actual_churn'].mean()
observed_uplift_top = control_churn_top - treated_churn_top

print(f"\nTop Quartile (Q4) Validation:")
print(f"  Control group churn rate:   {control_churn_top:.1%}")
print(f"  Treatment group churn rate: {treated_churn_top:.1%}")
print(f"  Observed uplift:            {observed_uplift_top:.1%}")
print(f"  ✓ {'PASS' if observed_uplift_top > 0 else 'FAIL'} - Top quartile shows positive uplift")

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save model
os.makedirs('../models', exist_ok=True)
final_model.save('../models/final_catboost_risk_weighted.pkl')
print("✓ Model saved to: models/final_catboost_risk_weighted.pkl")

# Save validation predictions
val_results = pd.DataFrame({
    'member_id': df_full.loc[X_val.index, 'member_id'],
    'risk_weighted_uplift_score': uplift_scores_val,
    'churn_risk': p0_val,
    'treatment_effect': treatment_effect_val,
    'actual_treatment': t_val.values,
    'actual_churn': y_val.values,
    'rank': pd.Series(uplift_scores_val).rank(ascending=False, method='first').values
})

os.makedirs('../results', exist_ok=True)
val_results.to_csv('../results/validation_predictions.csv', index=False)
print("✓ Validation predictions saved to: results/validation_predictions.csv")

# Save ROI curve data
roi_df.to_csv('../results/roi_curve_data.csv', index=False)
print("✓ ROI curve data saved to: results/roi_curve_data.csv")

# Save CV results
cv_results['fold_details'].to_csv('../results/cv_fold_details.csv', index=False)
print("✓ CV fold details saved to: results/cv_fold_details.csv")

print("\n" + "="*80)
print("PIPELINE COMPLETE!")
print("="*80)
print(f"\nKey Takeaways:")
print(f"1. Risk-weighted uplift successfully combines churn risk + treatment effect")
print(f"2. Optimal outreach size: {optimal_n} members")
print(f"3. Expected net profit: ${optimal_metrics['profit']:.2f}")
print(f"4. Model validated with 5-fold CV: Qini = {cv_results['mean_qini']:.4f}")
print("\nNext Steps:")
print("- Apply model to test set")
print("- Generate final ranked list for submission")
print("- Create executive presentation")
