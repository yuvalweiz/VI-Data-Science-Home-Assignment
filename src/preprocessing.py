import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self, config=None):
        self.config = config or {}
        # Reference date per instructions (cutoff)
        self.ref_date = pd.to_datetime(self.config.get('ref_date', '2025-07-15'))
        
        # Clinical definitions
        self.clinical_map = {
            'z71_counsel': ['Z71.3'],
            'i10_htn': ['I10'],
            'e11_t2dm': ['E11.9', 'E11'],
            'acute_low': ['J00', 'R51', 'A09'],
            'backpain_m54': ['M54.5']
        }
        
        # Web category definitions based on titles
        self.web_categories = {
            'cardiometab_pages': ['Diabetes', 'HTN', 'Cholesterol', 'Cardiometab', 'HbA1c', 'Blood pressure', 'glycemic'],
            'nutrition_pages': ['diet', 'fiber', 'eating', 'Nutrition'],
            'movement_pages': ['Aerobic', 'Strength', 'Cardio', 'Exercise', 'training'],
            'sleep_pages': ['Sleep', 'Restorative'],
            'resilience_pages': ['Stress', 'Meditation', 'Mindfulness'],
            'non_wellco_pages': ['Gadget', 'Game', 'release', 'movie', 'review']
        }

    def preprocess(self, data_dict, mode='train'):
        """
        Main orchestration feature engineering.
        Returns:
            df (pd.DataFrame): The feature matrix
        """
        logger.info(f"Starting advanced feature engineering (mode={mode})...")
        
        # 1. Base DataFrame
        if mode == 'train':
            # Ensure we have the base population
            if 'labels' in data_dict:
                base_df = data_dict['labels'].copy()
            else:
                raise ValueError("Training mode requires 'labels' dataframe.")
        else:
            # Inference mode: gather all unique member_ids
            ids = set()
            for key in ['web', 'app', 'claims']:
                if data_dict.get(key) is not None:
                    ids.update(data_dict[key]['member_id'].unique())
            base_df = pd.DataFrame({'member_id': list(ids)})

        # Convert date columns to datetime if they exist
        if 'signup_date' in base_df.columns:
            base_df['signup_date'] = pd.to_datetime(base_df['signup_date'])
        
        # 2. Static Features
        base_df = self._process_static(base_df)
        
        # 3. App Features
        if data_dict.get('app') is not None:
            base_df = self._process_app(base_df, data_dict['app'])
        else:
            # Fill with zeros if missing
            for col in ['app_sessions', 'app_recency', 'app_days_act']:
                base_df[col] = 0
                
        # 4. Web Features
        if data_dict.get('web') is not None:
            base_df = self._process_web(base_df, data_dict['web'])
        else:
            for col in list(self.web_categories.keys()) + ['web_total', 'web_recency', 'web_days_act']:
                base_df[col] = 0
            base_df['web_title_sequence'] = ""

        # 5. Claims Features
        if data_dict.get('claims') is not None:
            base_df = self._process_claims(base_df, data_dict['claims'])
        else:
            for col in list(self.clinical_map.keys()) + ['claims_total', 'claims_recency', 'comorbidity_n', 'comorbidity_score']:
                base_df[col] = 0

        # 6. Composites & Cleanup
        base_df = self._process_composites(base_df)
        
        # Final N/A fill
        base_df = base_df.fillna(0)
        
        return base_df

    def _process_static(self, df):
        if 'signup_date' in df.columns:
            # Tenure in days
            df['tenure_days'] = (self.ref_date - df['signup_date']).dt.days
            # New user flag (<30 days)
            df['new_user'] = (df['tenure_days'] < 30).astype(int)
        else:
            df['tenure_days'] = 0
            df['new_user'] = 0
        return df

    def _process_app(self, df, app_df):
        app_df = app_df.copy()
        app_df['timestamp'] = pd.to_datetime(app_df['timestamp'])
        
        # Filter before ref_date ?? Or assume data is cut appropriately.
        # Assuming provided data is valid history.
        
        # derived: date
        app_df['date'] = app_df['timestamp'].dt.date
        
        agg = app_df.groupby('member_id').agg({
            'timestamp': ['count', 'max'],
            'date': 'nunique'
        })
        agg.columns = ['app_sessions', 'last_app', 'app_days_act']
        agg = agg.reset_index()
        
        # Recency
        agg['app_recency'] = (self.ref_date - agg['last_app']).dt.days
        # Clip negative recency if data > ref_date (future data leakage prevention)
        agg['app_recency'] = agg['app_recency'].clip(lower=0)
        
        df = df.merge(agg[['member_id', 'app_sessions', 'app_recency', 'app_days_act']], on='member_id', how='left')
        
        # Fill NA for non-matches
        for col in ['app_sessions', 'app_days_act']:
            df[col] = df[col].fillna(0)
        df['app_recency'] = df['app_recency'].fillna(999) 
        
        return df

    def _process_web(self, df, web_df):
        web_df = web_df.copy()
        web_df['timestamp'] = pd.to_datetime(web_df['timestamp'])
        web_df['date'] = web_df['timestamp'].dt.date
        web_df['title'] = web_df['title'].fillna('')

        # 1. Category Counts
        # Helper to check keywords
        def count_keywords(text_series, keywords):
            # Create regex pattern
            pattern = '|'.join([k for k in keywords if k]) # simple OR
            return text_series.str.contains(pattern, case=False, regex=True).astype(int)

        for cat, kw_list in self.web_categories.items():
            web_df[f'is_{cat}'] = count_keywords(web_df['title'], kw_list)

        # Groupby
        aggs = {
            'timestamp': ['count', 'max'],
            'date': 'nunique',
            'title': lambda x: ' '.join(x) # Concat titles for embedding
        }
        # Add category sums
        for cat in self.web_categories.keys():
            aggs[f'is_{cat}'] = 'sum'
            
        web_agg = web_df.groupby('member_id').agg(aggs)
        
        # Flatten columns
        # Level 0 is column name, Level 1 is agg func
        # Manual renaming
        new_cols = []
        for col in web_agg.columns:
            if col[0] == 'timestamp':
                if col[1] == 'count': new_cols.append('web_total')
                elif col[1] == 'max': new_cols.append('last_web')
            elif col[0] == 'date':
                new_cols.append('web_days_act')
            elif col[0] == 'title':
                new_cols.append('web_title_sequence')
            elif col[0].startswith('is_'):
                new_cols.append(col[0].replace('is_', '')) # e.g. cardiometab_pages
                
        web_agg.columns = new_cols
        web_agg = web_agg.reset_index()
        
        # Recency
        web_agg['web_recency'] = (self.ref_date - web_agg['last_web']).dt.days
        web_agg['web_recency'] = web_agg['web_recency'].clip(lower=0)
        
        # Drop temp last_web
        if 'last_web' in web_agg.columns:
            web_agg = web_agg.drop(columns=['last_web'])

        df = df.merge(web_agg, on='member_id', how='left')
        
        # Fill NAs
        fill_zeros = list(self.web_categories.keys()) + ['web_total', 'web_days_act']
        df[fill_zeros] = df[fill_zeros].fillna(0)
        df['web_recency'] = df['web_recency'].fillna(999)
        df['web_title_sequence'] = df['web_title_sequence'].fillna("")
        
        return df

    def _process_claims(self, df, claims_df):
        c_df = claims_df.copy()
        c_df['diagnosis_date'] = pd.to_datetime(c_df['diagnosis_date'])
        
        # Specific cohorts
        for name, codes in self.clinical_map.items():
            # Check if icd_code starts with any of the prefixes
            # For strict matching (E11.9):
            # For prefix matching (E11):
            # The prompt implies specific codes like E11.9, but usually hierarchical. 
            # I'll check exact string match for now or startswith.
            pattern = '^(' + '|'.join(codes) + ')'
            c_df[f'is_{name}'] = c_df['icd_code'].str.contains(pattern, regex=True).astype(int)
            
        aggs = {
            'icd_code': ['count', 'nunique'],
            'diagnosis_date': 'max'
        }
        for name in self.clinical_map.keys():
            aggs[f'is_{name}'] = 'sum'
            
        c_agg = c_df.groupby('member_id').agg(aggs)
        
        new_cols = []
        for col in c_agg.columns:
            if col[0] == 'icd_code':
                if col[1] == 'count': new_cols.append('claims_total')
                elif col[1] == 'nunique': new_cols.append('comorbidity_n')
            elif col[0] == 'diagnosis_date':
                new_cols.append('last_claim')
            elif col[0].startswith('is_'):
                new_cols.append(col[0].replace('is_', ''))
                
        c_agg.columns = new_cols
        c_agg = c_agg.reset_index()
        
        # Recency
        c_agg['claims_recency'] = (self.ref_date - c_agg['last_claim']).dt.days
        c_agg['claims_recency'] = c_agg['claims_recency'].clip(lower=0)
        
        if 'last_claim' in c_agg.columns:
            c_agg = c_agg.drop(columns=['last_claim'])

        df = df.merge(c_agg, on='member_id', how='left')
        
        # Fill NAs
        fill_zeros = list(self.clinical_map.keys()) + ['claims_total', 'comorbidity_n']
        df[fill_zeros] = df[fill_zeros].fillna(0)
        df['claims_recency'] = df['claims_recency'].fillna(999)
        
        # Comorbidity Score (Weighted)
        # Assuming simple sum of specific condition counts or unique count?
        # Prompt says "unique ICDs" for comorbidity_n.
        # Let's create a weighted score based on Brief priorities if needed, 
        # but for now I'll stick to 'comorbidity_n' as the score or sum of key conditions.
        # Let's define comorbidity_score as sum of key chronic flags for uplift proxy.
        df['comorbidity_score'] = df['e11_t2dm'] + df['i10_htn']
        
        return df

    def _process_composites(self, df):
        # 1. wellco_engagement
        # sum of specific page category counts
        cats = ['cardiometab_pages', 'nutrition_pages', 'movement_pages', 'sleep_pages', 'resilience_pages']
        # Check if columns exist (they should)
        valid_cats = [c for c in cats if c in df.columns]
        df['wellco_engagement'] = df[valid_cats].sum(axis=1)

        # 2. clinical_cohort (multi-bin)
        # Any(Z71/I10/E11) -> 0, 1, 2+
        # Sum binary flags? The features are counts.
        # Let's count how many of these conditions have > 0 claims
        conditions = ['z71_counsel', 'i10_htn', 'e11_t2dm']
        # Convert to binary presence
        presence = df[conditions].apply(lambda x: x > 0).astype(int).sum(axis=1)
        df['clinical_cohort'] = presence # 0, 1, 2, 3

        # 3. rfm_norm
        # (1/(1+recency_app_web)) * (sessions+visits+claims)/tenure
        # Recency app web: min(app_recency, web_recency)
        # Replace 999 with something reasonable or keep 999 (inverse will be small)
        
        min_recency = df[['app_recency', 'web_recency']].min(axis=1)
        # Avoid division by zero in tenure
        safe_tenure = df['tenure_days'].replace(0, 1)
        
        activity_sum = df['app_sessions'] + df['web_total'] + df['claims_total']
        
        df['rfm_norm'] = (1.0 / (1.0 + min_recency)) * (activity_sum / safe_tenure)
        
        # 4. health_ratio (needed for proxy)
        # (health_visits / total) -> wellco_engagement / web_total
        safe_web_total = df['web_total'].replace(0, 1)
        df['health_ratio'] = df['wellco_engagement'] / safe_web_total
        
        # 5. risk_uplift_proxy
        # (e11 + i10 + z71) * health_ratio
        # This highlights high-risk people who are engaging with content (Persuadables?)
        risk_sum = df['e11_t2dm'] + df['i10_htn'] + df['z71_counsel']
        df['risk_uplift_proxy'] = risk_sum * df['health_ratio']

        # 6. PHASE 1: Advanced Interaction Features for Uplift
        # These capture heterogeneous treatment effects
        
        # 6a. High-risk disengaged (likely Persuadables)
        # Members with chronic conditions but low recent engagement
        df['highrisk_disengaged'] = df['comorbidity_score'] * (df['web_recency'] / 100.0)
        
        # 6b. Early adopter signal
        # New users with high WellCo engagement (responsive to outreach)
        df['early_adopter'] = df['new_user'] * df['wellco_engagement']
        
        # 6c. At-risk dormant
        # Clinical risk + long time since last activity
        min_recency_norm = df[['app_recency', 'web_recency', 'claims_recency']].min(axis=1) / 100.0
        df['atrisk_dormant'] = df['comorbidity_score'] * min_recency_norm
        
        # 6d. Engaged chronic (may be Sure Things or Persuadables)
        # High clinical risk + high engagement
        df['engaged_chronic'] = df['comorbidity_score'] * df['wellco_engagement']
        
        # 6e. Content diversity × clinical cohort
        # Members with diverse content consumption patterns
        content_diversity = (df[valid_cats] > 0).astype(int).sum(axis=1)  # Number of different content types
        df['content_diversity_clinical'] = content_diversity * df['clinical_cohort']
        
        # 6f. Recency × intensity interaction
        # Recent high-intensity users (may not need outreach)
        activity_intensity = df['app_sessions'] + df['web_total']
        df['recency_intensity'] = (1.0 / (1.0 + min_recency)) * activity_intensity
        
        # 6g. Clinical risk × low app usage (web-only users)
        # Identifies members who might benefit from app-focused outreach
        df['clinical_webonly'] = df['comorbidity_score'] * (df['web_total'] / (df['app_sessions'] + 1))
        
        # 6h. Tenure × engagement slope (proxy for trend)
        # Long-tenure members with low engagement may be churning
        df['tenure_engagement_ratio'] = df['tenure_days'] / (activity_sum + 1)

        return df
