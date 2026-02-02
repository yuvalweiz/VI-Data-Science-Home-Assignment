import pandas as pd
import os
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, data_dir):
        """
        Initialize DataLoader with the directory containing the csv files.
        """
        self.data_dir = data_dir
        self.required_files = ['web_visits.csv', 'app_usage.csv', 'claims.csv']
        # 'churn_labels.csv' is only required for training
        
    def load_data(self, mode='train'):
        """
        Load all datasets.
        mode: 'train' or 'test'. 
        If 'test', looks for 'test_' prefix or handles naming conventions.
        """
        if mode not in ['train', 'test']:
            raise ValueError("Mode must be 'train' or 'test'")
            
        data = {}
        prefix = "test_" if mode == 'test' else ""
        
        # Define file mappings based on mode
        files = {
            'web': f"{prefix}web_visits.csv",
            'app': f"{prefix}app_usage.csv",
            'claims': f"{prefix}claims.csv"
        }
        
        if mode == 'train':
            files['labels'] = "churn_labels.csv"
        elif mode == 'test':
             files['members'] = "test_members.csv" # Specific to test set based on file listing
            
        for key, filename in files.items():
            path = os.path.join(self.data_dir, filename)
            if os.path.exists(path):
                logger.info(f"Loading {filename}...")
                data[key] = pd.read_csv(path)
                
                # Convert timestamps
                if 'timestamp' in data[key].columns:
                    data[key]['timestamp'] = pd.to_datetime(data[key]['timestamp'])
                if 'diagnosis_date' in data[key].columns:
                    data[key]['diagnosis_date'] = pd.to_datetime(data[key]['diagnosis_date'])
                if 'signup_date' in data[key].columns:
                    data[key]['signup_date'] = pd.to_datetime(data[key]['signup_date'])
            else:
                logger.warning(f"File {filename} not found at {path}")
                data[key] = None
                
        return data
