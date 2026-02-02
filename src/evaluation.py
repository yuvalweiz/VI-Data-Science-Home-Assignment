import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
from sklift.metrics import qini_auc_score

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
                              If we predict 'Uplift' as 'Increase in Y', for bad outcomes we want NEGATIVE uplift.
                              However, for Qini calculation (sklift), it usually assumes:
                              - Lift = (Y_treat - Y_ctrl) in top segments.
                              - If Y is Churn, and we successfully target, Y_treat < Y_ctrl.
                              - So Lift is NEGATIVE.
                              - Qini score will be negative if the 'best' people have 'lowest' churn rate vs control.
                              
                              To get a POSITIVE Qini score for a GOOD churn model:
                              We should flip y_true (so 1=Retention) OR simply interpret negative Qini as good?
                              Standard practice: use "Gain" outcome. 
                              Let's internally flip Y if negative_outcome is True.
        """
        y_calc = y_true
        if negative_outcome:
            # Transform to Retention (Gain)
            # If Y=1 (Churn), NewY=0. If Y=0 (Retained), NewY=1.
            y_calc = 1 - y_true
            
            # Now 'uplift_score' should predict INCREASE in Retention.
            # If our model predicted 'Increase in Churn' (standard learner on y_true), 
            # then 'Increase in Retention' is correlated with NEGATIVE score.
            # So we should also flip the score if it wasn't already flipped.
            # Let's assume the user passes a score where HIGH is GOOD (Target these people).
            pass

        return qini_auc_score(y_calc, uplift_score, treatment)
        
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
