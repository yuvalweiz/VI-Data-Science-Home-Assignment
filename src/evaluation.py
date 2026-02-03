import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
from sklift.metrics import qini_auc_score, qini_curve
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)

class Evaluator:
    def __init__(self, config=None):
        self.config = config or {}
        
    def calculate_qini(self, y_true, uplift_score, treatment, negative_outcome=True):
        """
        Calculate Qini Area Under the Curve (AUUC).
        
        Args:
            y_true: True outcome (1=Churn).
            uplift_score: Predicted uplift.
            treatment: Treatment indicator (1=Treated).
            negative_outcome: If True, assumes outcome Y=1 is BAD (Churn).
        """
        y_calc = y_true
        if negative_outcome:
            # Transform to Retention (Gain)
            y_calc = 1 - y_true

        return qini_auc_score(y_calc, uplift_score, treatment)
    
    def calculate_roi(self, n, uplift_scores, y_true, treatment, 
                     cost_per_call=2.0, CLV=1200, return_details=False):
        """
        Calculate ROI for targeting top 'n' members.
        
        Cost Parameters (Low-End Estimates):
        - Secretary hourly wage: $15/hour
        - Average call duration: 8 minutes
        - Cost per call: $2.00
        
        Member Value:
        - Monthly subscription: ~$50
        - Average lifetime: 24 months
        - CLV: $1,200
        
        Args:
            n: Number of members to contact
            uplift_scores: Risk-weighted uplift predictions
            y_true: Actual churn outcomes
            treatment: Actual treatment received
            cost_per_call: Cost per outreach ($2 default)
            CLV: Customer lifetime value ($1200 default)
            return_details: If True, return detailed breakdown
        
        Returns:
            roi_metrics: Dict with profit, prevented_churns, cost, ROI%
        """
        if n == 0:
            return {
                'n': 0,
                'prevented_churns': 0,
                'revenue': 0,
                'cost': 0,
                'profit': 0,
                'roi_percent': 0
            }
        
        # Sort by uplift score (descending)
        ranked_indices = np.argsort(-uplift_scores)[:n]
        
        # Estimate prevented churns in top n
        # Use observed uplift in this segment
        control_mask = (treatment == 0)
        treated_mask = (treatment == 1)
        
        top_n_control_idx = ranked_indices[control_mask[ranked_indices]]
        top_n_treated_idx = ranked_indices[treated_mask[ranked_indices]]
        
        if len(top_n_control_idx) > 0 and len(top_n_treated_idx) > 0:
            churn_rate_control = y_true.iloc[top_n_control_idx].mean()
            churn_rate_treated = y_true.iloc[top_n_treated_idx].mean()
            observed_uplift = churn_rate_control - churn_rate_treated
        else:
            observed_uplift = 0
        
        # Expected prevented churns if we treat all n
        prevented_churns = max(0, n * observed_uplift)
        
        # Calculate profit
        revenue = prevented_churns * CLV
        cost = n * cost_per_call
        profit = revenue - cost
        
        roi = (profit / cost) * 100 if cost > 0 else 0
        
        result = {
            'n': n,
            'prevented_churns': prevented_churns,
            'revenue': revenue,
            'cost': cost,
            'profit': profit,
            'roi_percent': roi
        }
        
        if return_details:
            result['churn_rate_control'] = churn_rate_control if len(top_n_control_idx) > 0 else np.nan
            result['churn_rate_treated'] = churn_rate_treated if len(top_n_treated_idx) > 0 else np.nan
            result['observed_uplift'] = observed_uplift
        
        return result
    
    def find_optimal_n(self, uplift_scores, y_true, treatment, 
                       cost_per_call=2.0, CLV=1200, step=100):
        """
        Find optimal outreach size 'n' that maximizes profit.
        
        Args:
            uplift_scores: Risk-weighted uplift predictions
            y_true: Actual churn outcomes
            treatment: Actual treatment received
            cost_per_call: Cost per outreach
            CLV: Customer lifetime value
            step: Step size for n values to test
        
        Returns:
            optimal_n: Best value for n
            roi_curve: DataFrame with ROI metrics for all n values
        """
        n_values = list(range(step, len(uplift_scores), step))
        roi_results = []
        
        for n in n_values:
            roi_metrics = self.calculate_roi(n, uplift_scores, y_true, treatment, 
                                            cost_per_call, CLV, return_details=True)
            roi_results.append(roi_metrics)
        
        roi_df = pd.DataFrame(roi_results)
        optimal_idx = roi_df['profit'].idxmax()
        optimal_n = roi_df.loc[optimal_idx, 'n']
        
        return int(optimal_n), roi_df
    
    def cross_validate_uplift(self, model, X, y, treatment, cv=5, use_risk_weighted=True):
        """
        Perform K-fold stratified cross-validation for uplift models.
        
        Args:
            model: UpliftModel instance
            X: Features
            y: Outcome (churn)
            treatment: Treatment indicator
            cv: Number of folds
            use_risk_weighted: If True, use risk-weighted uplift scores
        
        Returns:
            cv_results: Dict with mean and std of metrics across folds
        """
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        fold_metrics = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            logger.info(f"Training fold {fold_idx + 1}/{cv}...")
            
            X_train_fold = X.iloc[train_idx]
            y_train_fold = y.iloc[train_idx]
            t_train_fold = treatment.iloc[train_idx]
            
            X_val_fold = X.iloc[val_idx]
            y_val_fold = y.iloc[val_idx]
            t_val_fold = treatment.iloc[val_idx]
            
            # Train model
            model.fit(X_train_fold, y_train_fold, t_train_fold)
            
            # Predict
            if use_risk_weighted:
                uplift_pred = model.predict_uplift_risk_weighted(X_val_fold)
            else:
                uplift_pred = model.predict_uplift(X_val_fold)
            
            # Calculate metrics
            qini_score = self.calculate_qini(y_val_fold, uplift_pred, t_val_fold)
            
            # Calculate ROI at different n values
            optimal_n, _ = self.find_optimal_n(uplift_pred, y_val_fold, t_val_fold, step=50)
            roi_at_optimal = self.calculate_roi(optimal_n, uplift_pred, y_val_fold, t_val_fold)
            
            fold_metrics.append({
                'fold': fold_idx,
                'qini': qini_score,
                'optimal_n': optimal_n,
                'max_profit': roi_at_optimal['profit'],
                'roi_percent': roi_at_optimal['roi_percent'],
                'mean_uplift': uplift_pred.mean(),
                'std_uplift': uplift_pred.std()
            })
        
        # Aggregate results
        metrics_df = pd.DataFrame(fold_metrics)
        
        cv_results = {
            'mean_qini': metrics_df['qini'].mean(),
            'std_qini': metrics_df['qini'].std(),
            'mean_optimal_n': metrics_df['optimal_n'].mean(),
            'mean_max_profit': metrics_df['max_profit'].mean(),
            'mean_roi_percent': metrics_df['roi_percent'].mean(),
            'fold_details': metrics_df
        }
        
        return cv_results
         
    def get_profit_optimization(self, df_results):
        """
        Calculate profit curve for optimal 'n'.
        df_results: DataFrame with ['member_id', 'uplift_score', 'comorbidity_score']
        """
        # Sort by uplift (Highest score = First to contact)
        df = df_results.sort_values('uplift_score', ascending=False).reset_index(drop=True)
        
        # CLV Estimate
        base_clv = self.config.get('clv_base', 100)
        df['estimated_clv'] = base_clv * (1 + 0.1 * df.get('comorbidity_score', 0))
        
        costs = [5, 10, 15, 20, 30]
        profits = {}
        
        for cost in costs:
            # Profit = (Uplift Probability * CLV) - Cost
            # Uplift Prob here acts as 'Probability of Saving' (Retention Gain).
            # We assume uplift_score is calibrated to probability scale [0, 1] or similar small diff.
            
            df['marginal_profit'] = (df['uplift_score'] * df['estimated_clv']) - cost
            df[f'cum_profit_{cost}'] = df['marginal_profit'].cumsum()
            profits[cost] = df[f'cum_profit_{cost}'].values
            
        return profits, df.index.values

    def plot_profit_curves(self, profits, n_values, save_path=None):
        plt.figure(figsize=(10, 6))
        for cost, curve in profits.items():
            plt.plot(n_values, curve, label=f'Cost ${cost}')
            
            # Find max
            max_idx = np.argmax(curve)
            plt.scatter(max_idx, curve[max_idx], s=50)
            plt.annotate(f'n={max_idx}', (max_idx, curve[max_idx]), textcoords="offset points", xytext=(0,10), ha='center')
            
        plt.title("Net Profit by Outreach Size (n)")
        plt.xlabel("Number of Members Contacted (n)")
        plt.ylabel("Estimated Net Profit")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
    
    def plot_roi_curve(self, roi_df, save_path=None):
        """
        Plot ROI curve showing profit vs outreach size.
        
        Args:
            roi_df: DataFrame from find_optimal_n()
            save_path: Optional path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Profit vs n
        axes[0, 0].plot(roi_df['n'], roi_df['profit'], 'b-', linewidth=2)
        max_idx = roi_df['profit'].idxmax()
        axes[0, 0].scatter(roi_df.loc[max_idx, 'n'], roi_df.loc[max_idx, 'profit'], 
                          color='red', s=100, zorder=5, label=f"Optimal n={int(roi_df.loc[max_idx, 'n'])}")
        axes[0, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        axes[0, 0].set_xlabel('Outreach Size (n)')
        axes[0, 0].set_ylabel('Net Profit ($)')
        axes[0, 0].set_title('Net Profit vs Outreach Size')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: ROI% vs n
        axes[0, 1].plot(roi_df['n'], roi_df['roi_percent'], 'g-', linewidth=2)
        axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        axes[0, 1].set_xlabel('Outreach Size (n)')
        axes[0, 1].set_ylabel('ROI (%)')
        axes[0, 1].set_title('Return on Investment vs Outreach Size')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Revenue and Cost
        axes[1, 0].plot(roi_df['n'], roi_df['revenue'], 'b-', label='Revenue', linewidth=2)
        axes[1, 0].plot(roi_df['n'], roi_df['cost'], 'r-', label='Cost', linewidth=2)
        axes[1, 0].set_xlabel('Outreach Size (n)')
        axes[1, 0].set_ylabel('Amount ($)')
        axes[1, 0].set_title('Revenue and Cost vs Outreach Size')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Prevented Churns
        axes[1, 1].plot(roi_df['n'], roi_df['prevented_churns'], 'purple', linewidth=2)
        axes[1, 1].set_xlabel('Outreach Size (n)')
        axes[1, 1].set_ylabel('Prevented Churns')
        axes[1, 1].set_title('Expected Prevented Churns vs Outreach Size')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

