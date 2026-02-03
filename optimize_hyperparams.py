"""
Hyperparameter Optimization for CatBoost T-Learner using Optuna
GPU-accelerated for RTX 4090
"""
import pandas as pd
import numpy as np
import yaml
import optuna
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
from src.data_loader import DataLoader
from src.preprocessing import FeatureEngineer
from src.evaluation import Evaluator

# Load config
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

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

# Split data
X_train, X_val, y_train, y_val, t_train, t_val = train_test_split(
    X, y, t, test_size=0.2, random_state=config['random_seed'], stratify=y
)

evaluator = Evaluator(config)

def objective(trial):
    """
    Optuna objective function for T-Learner hyperparameter optimization
    """
    # Suggest hyperparameters
    params = {
        'iterations': trial.suggest_int('iterations', 500, 2000),
        'depth': trial.suggest_int('depth', 6, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'border_count': trial.suggest_int('border_count', 32, 255),
        'random_seed': config['random_seed'],
        'verbose': 0,
        'task_type': 'GPU',  # RTX 4090
        'devices': '0'
    }
    
    # Train T-Learner
    try:
        # Control model
        model_ctrl = CatBoostClassifier(**params)
        model_ctrl.fit(X_train[t_train==0], y_train[t_train==0])
        
        # Treatment model
        model_trt = CatBoostClassifier(**params)
        model_trt.fit(X_train[t_train==1], y_train[t_train==1])
        
        # Predict uplift on validation
        p0 = model_ctrl.predict_proba(X_val)[:, 1]
        p1 = model_trt.predict_proba(X_val)[:, 1]
        uplift = p0 - p1
        
        # Calculate Qini coefficient
        qini = evaluator.calculate_qini(y_val, uplift, t_val)
        
        return qini
        
    except Exception as e:
        print(f"Trial failed: {e}")
        return -999  # Return very bad score on failure

# Create study
print("\nStarting Optuna hyperparameter optimization...")
print("Using GPU (RTX 4090) for acceleration")
print("This may take 2-4 hours depending on n_trials\n")

study = optuna.create_study(
    direction='maximize',
    study_name='catboost_t_learner_qini',
    sampler=optuna.samplers.TPESampler(seed=config['random_seed'])
)

# Run optimization
study.optimize(objective, n_trials=30, show_progress_bar=True)

# Print results
print("\n" + "="*60)
print("OPTIMIZATION COMPLETE")
print("="*60)
print(f"\nBest Qini Score: {study.best_value:.4f}")
print("\nBest Hyperparameters:")
for key, value in study.best_params.items():
    print(f"  {key}: {value}")

# Save best params to config
best_params = study.best_params
best_params['task_type'] = 'GPU'
best_params['devices'] = '0'
best_params['random_seed'] = config['random_seed']
best_params['verbose'] = 0

config['catboost_best_params'] = best_params

with open('configs/config_optimized.yaml', 'w') as f:
    yaml.dump(config, f)

print(f"\nSaved optimized config to: configs/config_optimized.yaml")

# Optionally save study for visualization
import joblib
joblib.dump(study, 'output/optuna_study.pkl')
print("Saved Optuna study to: output/optuna_study.pkl")
print("\nTo visualize:")
print("  import optuna")
print("  study = joblib.load('output/optuna_study.pkl')")
print("  optuna.visualization.plot_optimization_history(study).show()")
