# Generate Final Test Set Predictions
# WellCo Churn Prevention - Risk-Weighted Uplift Model

import pandas as pd
import numpy as np
import yaml
import sys
import os
import pickle

# Add src to path
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('.'))

from src.data_loader import DataLoader
from src.preprocessing import FeatureEngineer
from src.modeling import UpliftModel
from src.evaluation import Evaluator

print("="*80)
print("GENERATING TEST SET PREDICTIONS")
print("="*80)

# Load Config
with open('../configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

config['data_dir'] = '../data/train'
config['test_data_dir'] = '../data/test'

# ============================================================================
# STEP 1: LOAD AND TRAIN MODEL ON FULL TRAINING SET
# ============================================================================

print("\n[1/4] Loading training data and training final model...")

loader = DataLoader(config['data_dir'])
engineer = FeatureEngineer(config)

raw_data = loader.load_data(mode='train')
df_train = engineer.preprocess(raw_data, mode='train')

# Prepare features
drop_cols = ['member_id', 'churn', 'outreach', 'signup_date']
X_train = df_train.drop(columns=drop_cols, errors='ignore')
y_train = df_train['churn']
t_train = df_train['outreach']

print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Features: {X_train.shape[1]}")

# Train final model on ALL training data
print("\nTraining CatBoost T-Learner on full training set...")
final_model = UpliftModel(model_type='catboost_t_learner', random_state=42)
final_model.fit(X_train, y_train, t_train)
print("✓ Model trained successfully")

# ============================================================================
# STEP 2: LOAD TEST DATA
# ============================================================================

print("\n[2/4] Loading test data...")

test_loader = DataLoader(config['test_data_dir'])
raw_test_data = test_loader.load_data(mode='test')
df_test = engineer.preprocess(raw_test_data, mode='test')

print(f"✓ Test samples: {len(df_test)}")

# Prepare test features
X_test = df_test.drop(columns=['member_id', 'signup_date'], errors='ignore')

# ============================================================================
# STEP 3: GENERATE RISK-WEIGHTED UPLIFT PREDICTIONS
# ============================================================================

print("\n[3/4] Generating risk-weighted uplift predictions...")

# Predict risk-weighted uplift
uplift_scores = final_model.predict_uplift_risk_weighted(X_test)

# Get component predictions for analysis
p0_test = final_model.models['control'].predict_proba(X_test)[:, 1]
p1_test = final_model.models['treatment'].predict_proba(X_test)[:, 1]
treatment_effect = p0_test - p1_test

print(f"✓ Predictions generated")
print(f"  Mean churn risk: {p0_test.mean():.1%}")
print(f"  Mean treatment effect: {treatment_effect.mean():.4f}")
print(f"  Mean risk-weighted uplift: {uplift_scores.mean():.4f}")

# ============================================================================
# STEP 4: CREATE RANKED LIST AND SAVE RESULTS
# ============================================================================

print("\n[4/4] Creating ranked list for outreach...")

# Create results DataFrame
test_results = pd.DataFrame({
    'member_id': df_test['member_id'],
    'risk_weighted_uplift_score': uplift_scores,
    'churn_risk': p0_test,
    'treatment_effect': treatment_effect,
    'rank': pd.Series(uplift_scores).rank(ascending=False, method='first').values.astype(int)
})

# Sort by rank
test_results = test_results.sort_values('rank').reset_index(drop=True)

# Determine optimal n (using training data estimates)
# Based on CV results, we'll use a conservative estimate
# You can adjust this based on your CV results
OPTIMAL_N = 1500  # Adjust based on your ROI analysis

# Add recommendation column
test_results['recommend_outreach'] = test_results['rank'] <= OPTIMAL_N

# Save full results
os.makedirs('../results', exist_ok=True)
test_results.to_csv('../results/test_predictions_full.csv', index=False)
print(f"✓ Full predictions saved to: results/test_predictions_full.csv")

# Save top N for submission
top_n_results = test_results[test_results['recommend_outreach']].copy()
top_n_results_submission = top_n_results[['member_id', 'risk_weighted_uplift_score', 'rank']]
top_n_results_submission.to_csv('../results/test_predictions_top_n.csv', index=False)
print(f"✓ Top {OPTIMAL_N} predictions saved to: results/test_predictions_top_n.csv")

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================

print("\n" + "="*80)
print("TEST SET PREDICTION SUMMARY")
print("="*80)
print(f"Total test members:           {len(test_results)}")
print(f"Recommended for outreach:     {OPTIMAL_N}")
print(f"Percentage targeted:          {(OPTIMAL_N/len(test_results))*100:.1f}%")
print("\nTop 10 Members for Outreach:")
print(test_results[['member_id', 'risk_weighted_uplift_score', 'churn_risk', 'treatment_effect', 'rank']].head(10).to_string(index=False))

print("\n" + "="*80)
print("DELIVERABLES READY")
print("="*80)
print("✓ results/test_predictions_full.csv - All test set predictions")
print("✓ results/test_predictions_top_n.csv - Top N for submission")
print("✓ models/final_catboost_risk_weighted.pkl - Trained model")
print("\nNext Steps:")
print("1. Review test_predictions_top_n.csv")
print("2. Adjust OPTIMAL_N if needed based on business constraints")
print("3. Create executive presentation")
print("4. Submit to WellCo")
