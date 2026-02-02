import argparse
import logging
import sys
import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_loader import DataLoader
from src.preprocessing import FeatureEngineer
from src.modeling import UpliftModel
from src.evaluation import Evaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description="WellCo Churn Prediction Pipeline")
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    parser.add_argument('--model_type', type=str, default=None, 
                        help='Override model type (logistic_s_learner, catboost_t_learner, nn_t_learner, nn_embedding_t_learner)')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    # Override config with CLI args
    if args.model_type:
        config['model_type'] = args.model_type
        
    logger.info(f"Loaded config: {config}")
    
    # Initialize components
    loader = DataLoader(config['data_dir'])
    engineer = FeatureEngineer(config)
    evaluator = Evaluator(config)
    
    # 1. Load & Preprocess Train
    logger.info("Loading and Preprocessing Training Data...")
    raw_train = loader.load_data(mode='train')
    df_train = engineer.preprocess(raw_train, mode='train')
    
    # 2. Modeling (Train/Val Split)
    logger.info("Splitting data...")
    # Exclude non-feature columns. Keep 'web_title_sequence' if needed by model, handled inside UpliftModel.
    exclude_cols = ['member_id', 'churn', 'outreach', 'signup_date']
    # Note: UpliftModel handles 'web_title_sequence' logic.
    feature_cols = [c for c in df_train.columns if c not in exclude_cols]
    
    X = df_train[feature_cols]
    y = df_train['churn']
    t = df_train['outreach']
    
    X_train, X_val, y_train, y_val, t_train, t_val = train_test_split(
        X, y, t, test_size=0.2, random_state=config['random_seed'], stratify=y
    )
    
    logger.info(f"Training {config['model_type']} on {len(X_train)} samples...")
    model = UpliftModel(model_type=config['model_type'], random_state=config['random_seed'])
    model.fit(X_train, y_train, t_train)
    
    # 3. Validation & Evaluation
    logger.info("Evaluating on Validation Set...")
    val_uplift = model.predict_uplift(X_val)
    
    # Qini Score
    # Note: We assume target is Churn (Bad). Evaluation class handles inversion if implemented.
    # Here we pass negative_outcome=True implicitly or explicitly.
    qini = evaluator.calculate_qini(y_val, val_uplift, t_val)
    logger.info(f"Validation Qini Coefficient: {qini:.4f}")
    
    # Profit Optimization
    val_results = pd.DataFrame({
        'member_id': df_train.iloc[X_val.index]['member_id'],
        'uplift_score': val_uplift,
        'comorbidity_score': df_train.iloc[X_val.index].get('comorbidity_score', 0)
    })
    
    logger.info("Generating Profit Curves...")
    profits, n_values = evaluator.get_profit_optimization(val_results)
    
    if not os.path.exists(config['output_dir']):
        os.makedirs(config['output_dir'])
        
    evaluator.plot_profit_curves(profits, n_values, save_path=os.path.join(config['output_dir'], "profit_sensitivity.png"))
    
    # 4. Final Prediction on Test
    logger.info("Generating Final Submission...")
    
    test_loader = DataLoader(config['test_data_dir'])
    raw_test = test_loader.load_data(mode='test')
    df_test = engineer.preprocess(raw_test, mode='test')
    
    # Ensure columns match (Handle zeros for missing)
    # Also handle 'web_title_sequence' if missing
    for col in feature_cols:
        if col not in df_test.columns:
            if col == 'web_title_sequence':
                df_test[col] = ""
            else:
                df_test[col] = 0
            
    X_test = df_test[feature_cols]
    test_uplift = model.predict_uplift(X_test)
    
    df_test['uplift_score'] = test_uplift
    
    # Rank
    submission = df_test.sort_values('uplift_score', ascending=False)
    submission['rank'] = range(1, len(submission) + 1)
    
    sub_path = os.path.join(config['output_dir'], "submission.csv")
    submission[['member_id', 'uplift_score', 'rank']].to_csv(sub_path, index=False)
    logger.info(f"Submission saved to {sub_path}")

if __name__ == "__main__":
    main()
