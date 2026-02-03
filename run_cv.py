"""
5-Fold Stratified Cross-Validation for Uplift Models
Stratified by clinical_cohort to ensure balanced evaluation
"""
import pandas as pd
import numpy as np
import yaml
from sklearn.model_selection import StratifiedKFold
from src.data_loader import DataLoader
from src.preprocessing import FeatureEngineer
from src.modeling import UpliftModel
from src.evaluation import Evaluator

# Load config
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Check if optimized config exists
try:
    with open('configs/config_optimized.yaml', 'r') as f:
        config_opt = yaml.safe_load(f)
        if 'catboost_best_params' in config_opt:
            print("Using optimized hyperparameters from config_optimized.yaml")
            config = config_opt
except FileNotFoundError:
    print("No optimized config found, using default parameters")

# Load and preprocess data
print("Loading data...")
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

# Create stratification variable: clinical_cohort × outreach
# This ensures each fold has balanced distribution of both
strat_var = df_full['clinical_cohort'].astype(str) + '_' + df_full['outreach'].astype(str)

evaluator = Evaluator(config)

# Define models to evaluate
models_to_test = [
    ('Logistic S-Learner', 'logistic_s_learner'),
    ('CatBoost T-Learner', 'catboost_t_learner'),
    ('Neural Network T-Learner', 'nn_t_learner'),
]

# Run 5-Fold CV for each model
print("\n" + "="*70)
print("5-FOLD STRATIFIED CROSS-VALIDATION")
print("="*70)
print(f"Stratification: clinical_cohort × outreach")
print(f"Number of folds: 5")
print(f"Random seed: {config['random_seed']}\n")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config['random_seed'])

results = []

for model_name, model_type in models_to_test:
    print(f"\n{'='*70}")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    qini_scores = []
    fold_num = 1
    
    for train_idx, val_idx in skf.split(X, strat_var):
        print(f"\nFold {fold_num}/5...")
        
        # Split data
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        t_train, t_val = t.iloc[train_idx], t.iloc[val_idx]
        
        # Train model
        model = UpliftModel(model_type=model_type, random_state=config['random_seed'])
        model.fit(X_train, y_train, t_train)
        
        # Predict uplift
        uplift = model.predict_uplift(X_val)
        
        # Calculate Qini
        qini = evaluator.calculate_qini(y_val, uplift, t_val)
        qini_scores.append(qini)
        
        print(f"  Qini: {qini:.4f}")
        
        fold_num += 1
    
    # Calculate statistics
    mean_qini = np.mean(qini_scores)
    std_qini = np.std(qini_scores)
    
    results.append({
        'Model': model_name,
        'Mean_Qini': mean_qini,
        'Std_Qini': std_qini,
        'Fold_Scores': qini_scores
    })
    
    print(f"\n{model_name} Results:")
    print(f"  Mean Qini: {mean_qini:.4f} ± {std_qini:.4f}")
    print(f"  Individual Folds: {[f'{q:.4f}' for q in qini_scores]}")

# Print summary table
print("\n" + "="*70)
print("CROSS-VALIDATION SUMMARY")
print("="*70)
print(f"{'Model':<30} {'Mean Qini':<15} {'Std Qini':<15}")
print("-"*70)

for result in sorted(results, key=lambda x: x['Mean_Qini'], reverse=True):
    print(f"{result['Model']:<30} {result['Mean_Qini']:<15.4f} {result['Std_Qini']:<15.4f}")

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv('output/cv_results.csv', index=False)
print(f"\nResults saved to: output/cv_results.csv")

# Identify best model
best_model = max(results, key=lambda x: x['Mean_Qini'])
print(f"\n🏆 Best Model: {best_model['Model']}")
print(f"   Mean Qini: {best_model['Mean_Qini']:.4f} ± {best_model['Std_Qini']:.4f}")
