"""
Experiment 3: Transformed Outcome Method
Direct uplift optimization using transformed target variable

Key Insight: Instead of T-Learner (two models), use single model with:
  Z = Y × (2T - 1)  (simplified version)
  
This directly encodes the uplift signal:
  - If T=1 (treated) and Y=1 (churned): Z = +1 (bad, treatment didn't help)
  - If T=1 (treated) and Y=0 (stayed):  Z = -1 (good, treatment helped)
  - If T=0 (control) and Y=1 (churned): Z = -1 (would benefit from treatment)
  - If T=0 (control) and Y=0 (stayed):  Z = +1 (doesn't need treatment)

Model learns to predict who benefits from treatment directly!
"""
import pandas as pd
import numpy as np
import yaml
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostRegressor
from src.data_loader import DataLoader
from src.preprocessing import FeatureEngineer
from src.evaluation import Evaluator

# Load config
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Load data
print("="*70)
print("EXPERIMENT 3: Transformed Outcome Method")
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

print("\nTransformed Outcome Formula:")
print("  Z = Y × (2T - 1)")
print("  where Y=churn (1=churned, 0=stayed)")
print("        T=outreach (1=treated, 0=control)")
print("\nInterpretation:")
print("  High Z → Member doesn't benefit from outreach")
print("  Low Z  → Member benefits from outreach (PERSUADABLE)")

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
    
    # Create transformed outcome
    Z_train = y_train.values * (2 * t_train.values - 1)
    
    print("Training single model on transformed outcome...")
    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.1,
        random_seed=config['random_seed'],
        verbose=0
    )
    model.fit(X_train, Z_train)
    
    # Predict uplift (negative Z means high uplift)
    Z_pred = model.predict(X_val)
    uplift = -Z_pred  # Flip sign: lower Z = higher uplift
    
    # Calculate Qini
    qini = evaluator.calculate_qini(y_val, uplift, t_val)
    
    print(f"  Qini: {qini:.4f}")
    print(f"  Uplift range: [{uplift.min():.3f}, {uplift.max():.3f}]")
    print(f"  Mean uplift: {uplift.mean():.3f}")
    
    qini_scores.append(qini)
    fold_num += 1

# Summary
print("\n" + "="*70)
print("EXPERIMENT 3 RESULTS")
print("="*70)

mean_qini = np.mean(qini_scores)
std_qini = np.std(qini_scores)

print(f"\nTransformed Outcome Method:")
print(f"  Mean Qini: {mean_qini:.4f} ± {std_qini:.4f}")
print(f"  Individual Folds: {[f'{q:.4f}' for q in qini_scores]}")

# Save results
results_df = pd.DataFrame({
    'fold': range(1, 6),
    'qini': qini_scores
})
results_df.to_csv('output/experiment3_results.csv', index=False)
print(f"\nResults saved to: output/experiment3_results.csv")

# Determine if this is an improvement
baseline_qini = 0.0090  # From Phase 1

print("\n" + "="*70)
if mean_qini > baseline_qini:
    improvement = ((mean_qini - baseline_qini) / baseline_qini) * 100
    print(f"✅ IMPROVEMENT: +{improvement:.1f}% over baseline")
    print(f"   Baseline: {baseline_qini:.4f}")
    print(f"   New:      {mean_qini:.4f}")
    print("\n   RECOMMENDATION: Adopt Transformed Outcome Method")
else:
    print(f"❌ NO IMPROVEMENT")
    print(f"   Baseline: {baseline_qini:.4f}")
    print(f"   New:      {mean_qini:.4f}")
    print("\n   RECOMMENDATION: Keep current approach")
print("="*70)
