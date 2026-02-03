"""
Experiment 2: Churn Risk × Uplift Decomposition
Strategy: Target high-risk members first, then rank by uplift

Key Insight: Uplift = P(churn|ctrl) - P(churn|trt)
For high impact, we want:
  1. P(churn|ctrl) is HIGH (member will churn without help)
  2. P(churn|trt) is LOW (outreach helps)
  
This means: Uplift is HIGH AND baseline risk is HIGH
"""
import pandas as pd
import numpy as np
import yaml
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
from src.data_loader import DataLoader
from src.preprocessing import FeatureEngineer
from src.evaluation import Evaluator

# Load config
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Load data
print("="*70)
print("EXPERIMENT 2: Churn Risk × Uplift Decomposition")
print("="*70)
print("\nLoading data...")
loader = DataLoader(config['data_dir'])
engineer = FeatureEngineer(config)
raw_data = loader.load_data(mode='train')
df_full = engineer.preprocess(raw_data, mode='train')

# Prepare features
exclude_cols = ['member_id', 'churn', 'outreach', 'signup_date', 'web_title_sequence']
features = [c for c in df_full.columns if c not in exclude_cols]

X = df_full[features]
y = df_full['churn']
t = df_full['outreach']

strat_var = df_full['clinical_cohort'].astype(str) + '_' + df_full['outreach'].astype(str)
evaluator = Evaluator(config)

print("\nStrategy:")
print("  1. Train churn risk model on CONTROL group only")
print("  2. Predict P(churn | no outreach) for everyone")
print("  3. Train T-Learner for uplift")
print("  4. Final score = P(churn|ctrl) × Uplift")
print("     (prioritizes high-risk members who respond to outreach)")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config['random_seed'])
qini_scores = []
fold_num = 1

for train_idx, val_idx in skf.split(X, strat_var):
    print(f"\n{'='*70}")
    print(f"Fold {fold_num}/5")
    print(f"{'='*70}")
    
    # Split data
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    t_train, t_val = t.iloc[train_idx], t.iloc[val_idx]
    
    # Step 1: Train churn risk model on CONTROL group
    print("Step 1: Training baseline churn risk model (control group only)...")
    ctrl_mask = (t_train == 0)
    risk_model = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.1,
        random_seed=config['random_seed'],
        verbose=0
    )
    risk_model.fit(X_train[ctrl_mask], y_train[ctrl_mask])
    
    # Step 2: Predict baseline churn risk for validation set
    print("Step 2: Predicting baseline churn risk...")
    p_churn_ctrl = risk_model.predict_proba(X_val)[:, 1]
    
    # Step 3: Train T-Learner for uplift
    print("Step 3: Training T-Learner for uplift...")
    model_ctrl = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.1,
        random_seed=config['random_seed'],
        verbose=0
    )
    model_trt = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.1,
        random_seed=config['random_seed'],
        verbose=0
    )
    
    model_ctrl.fit(X_train[t_train==0], y_train[t_train==0])
    model_trt.fit(X_train[t_train==1], y_train[t_train==1])
    
    p0 = model_ctrl.predict_proba(X_val)[:, 1]
    p1 = model_trt.predict_proba(X_val)[:, 1]
    uplift = p0 - p1
    
    # Step 4: Combine risk × uplift
    print("Step 4: Computing risk-weighted uplift score...")
    # Normalize both to [0, 1] for fair weighting
    risk_norm = (p_churn_ctrl - p_churn_ctrl.min()) / (p_churn_ctrl.max() - p_churn_ctrl.min() + 1e-8)
    uplift_norm = (uplift - uplift.min()) / (uplift.max() - uplift.min() + 1e-8)
    
    # Weighted score: prioritize high-risk members
    risk_weighted_uplift = 0.6 * risk_norm + 0.4 * uplift_norm
    
    # Calculate Qini for different strategies
    qini_standard = evaluator.calculate_qini(y_val, uplift, t_val)
    qini_risk_weighted = evaluator.calculate_qini(y_val, risk_weighted_uplift, t_val)
    qini_risk_only = evaluator.calculate_qini(y_val, p_churn_ctrl, t_val)
    
    print(f"\n  Qini (Standard Uplift):        {qini_standard:.4f}")
    print(f"  Qini (Risk-Weighted Uplift):   {qini_risk_weighted:.4f}")
    print(f"  Qini (Risk Only):              {qini_risk_only:.4f}")
    
    qini_scores.append({
        'fold': fold_num,
        'standard': qini_standard,
        'risk_weighted': qini_risk_weighted,
        'risk_only': qini_risk_only
    })
    
    fold_num += 1

# Summary
print("\n" + "="*70)
print("EXPERIMENT 2 RESULTS")
print("="*70)

df_results = pd.DataFrame(qini_scores)
print("\nMean Qini Scores:")
print(f"  Standard Uplift:        {df_results['standard'].mean():.4f} ± {df_results['standard'].std():.4f}")
print(f"  Risk-Weighted Uplift:   {df_results['risk_weighted'].mean():.4f} ± {df_results['risk_weighted'].std():.4f}")
print(f"  Risk Only (baseline):   {df_results['risk_only'].mean():.4f} ± {df_results['risk_only'].std():.4f}")

# Save results
df_results.to_csv('output/experiment2_results.csv', index=False)
print(f"\nResults saved to: output/experiment2_results.csv")

# Determine if this is an improvement
baseline_qini = 0.0090  # From Phase 1
best_qini = df_results['risk_weighted'].mean()

print("\n" + "="*70)
if best_qini > baseline_qini:
    improvement = ((best_qini - baseline_qini) / baseline_qini) * 100
    print(f"✅ IMPROVEMENT: +{improvement:.1f}% over baseline")
    print(f"   Baseline: {baseline_qini:.4f}")
    print(f"   New:      {best_qini:.4f}")
    print("\n   RECOMMENDATION: Adopt risk-weighted uplift strategy")
else:
    print(f"❌ NO IMPROVEMENT")
    print(f"   Baseline: {baseline_qini:.4f}")
    print(f"   New:      {best_qini:.4f}")
    print("\n   RECOMMENDATION: Keep current approach")
print("="*70)
