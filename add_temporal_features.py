"""
Add temporal features to preprocessing.py
30/60/90-day engagement windows and trend indicators
"""

temporal_features_code = '''
    def _process_temporal_features(self, df, web_df, app_df):
        """
        Add temporal engagement patterns:
        - 30/60/90-day rolling windows
        - Trend indicators (increasing/decreasing)
        - Time since last health content
        """
        if web_df is None or app_df is None:
            # Fill with zeros if data missing
            for window in [30, 60, 90]:
                df[f'web_last_{window}d'] = 0
                df[f'app_last_{window}d'] = 0
            df['engagement_trend'] = 0
            df['days_since_health_content'] = 999
            return df
        
        web_df = web_df.copy()
        app_df = app_df.copy()
        
        web_df['timestamp'] = pd.to_datetime(web_df['timestamp'])
        app_df['timestamp'] = pd.to_datetime(app_df['timestamp'])
        
        # Calculate days before reference date
        web_df['days_ago'] = (self.ref_date - web_df['timestamp']).dt.days
        app_df['days_ago'] = (self.ref_date - app_df['timestamp']).dt.days
        
        # Web activity in time windows
        for window in [30, 60, 90]:
            web_window = web_df[web_df['days_ago'] <= window]
            web_counts = web_window.groupby('member_id').size().reset_index(name=f'web_last_{window}d')
            df = df.merge(web_counts, on='member_id', how='left')
            df[f'web_last_{window}d'] = df[f'web_last_{window}d'].fillna(0)
        
        # App activity in time windows
        for window in [30, 60, 90]:
            app_window = app_df[app_df['days_ago'] <= window]
            app_counts = app_window.groupby('member_id').size().reset_index(name=f'app_last_{window}d')
            df = df.merge(app_counts, on='member_id', how='left')
            df[f'app_last_{window}d'] = df[f'app_last_{window}d'].fillna(0)
        
        # Engagement trend: (last_30d - last_60_90d) / last_60_90d
        # Positive = increasing engagement, Negative = decreasing
        df['last_60_90d'] = (df['web_last_90d'] + df['app_last_90d']) - (df['web_last_60d'] + df['app_last_60d'])
        df['last_30d'] = df['web_last_30d'] + df['app_last_30d']
        
        # Avoid division by zero
        safe_denominator = df['last_60_90d'].replace(0, 1)
        df['engagement_trend'] = (df['last_30d'] - df['last_60_90d']) / safe_denominator
        
        # Time since last health content visit
        if 'title' in web_df.columns:
            # Check for health-related keywords
            health_keywords = ['diabetes', 'hypertension', 'nutrition', 'diet', 'exercise', 'sleep', 'stress']
            pattern = '|'.join(health_keywords)
            web_df['is_health'] = web_df['title'].fillna('').str.contains(pattern, case=False, regex=True)
            
            health_web = web_df[web_df['is_health']]
            if len(health_web) > 0:
                last_health = health_web.groupby('member_id')['days_ago'].min().reset_index()
                last_health.columns = ['member_id', 'days_since_health_content']
                df = df.merge(last_health, on='member_id', how='left')
            else:
                df['days_since_health_content'] = 999
        else:
            df['days_since_health_content'] = 999
        
        df['days_since_health_content'] = df['days_since_health_content'].fillna(999)
        
        # Clean up temporary columns
        df = df.drop(columns=['last_60_90d', 'last_30d'], errors='ignore')
        
        return df
'''

print("Temporal features code generated.")
print("\nTo add to preprocessing.py:")
print("1. Add method _process_temporal_features to FeatureEngineer class")
print("2. Call it in preprocess() method after _process_web and _process_app")
print("\nCode snippet saved to variable 'temporal_features_code'")
print("\nThis will add 9 new features:")
print("  - web_last_30d, web_last_60d, web_last_90d")
print("  - app_last_30d, app_last_60d, app_last_90d")
print("  - engagement_trend")
print("  - days_since_health_content")
