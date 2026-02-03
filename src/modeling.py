import pandas as pd
import numpy as np
import logging
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from collections import Counter
import itertools

logger = logging.getLogger(__name__)

# --- Neural Networks ---

class SimpleNN(nn.Module):
    def __init__(self, input_dim):
        super(SimpleNN, self).__init__()
        self.layer1 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.dropout(x)
        x = self.relu(self.layer2(x))
        x = self.sigmoid(self.layer3(x))
        return x

class EmbeddingNN(nn.Module):
    def __init__(self, dense_dim, vocab_size, embed_dim=16):
        super(EmbeddingNN, self).__init__()
        # Text embedding
        # EmbeddingBag is efficient for "mean of bag of words"
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode='mean')
        
        # Dense Network
        self.layer1 = nn.Linear(dense_dim + embed_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, dense_x, text_offsets):
        # text_offsets: tuple(text_indices, offsets)
        text_idx, offsets = text_offsets
        embedded = self.embedding(text_idx, offsets)
        
        # Concatenate
        combined = torch.cat((dense_x, embedded), dim=1)
        
        x = self.relu(self.layer1(combined))
        x = self.dropout(x)
        x = self.relu(self.layer2(x))
        x = self.sigmoid(self.layer3(x))
        return x

# --- Helper for Text Processing ---

class TextTokenizer:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        
    def fit(self, text_series):
        # Tokenize by splitting on space
        all_tokens = itertools.chain.from_iterable(
            text_series.fillna("").str.lower().str.split()
        )
        counter = Counter(all_tokens)
        # 0 is padding/unknown
        top_tokens = counter.most_common(self.vocab_size - 1)
        
        self.word2idx = {word: i+1 for i, (word, _) in enumerate(top_tokens)}
        self.idx2word = {i: word for word, i in self.word2idx.items()}
        
    def transform(self, text_series):
        # Returns list of indices for specific utilization
        indices_list = []
        for text in text_series.fillna(""):
            tokens = text.lower().split()
            idxs = [self.word2idx.get(t, 0) for t in tokens if t in self.word2idx] # Skip unknown or map to 0?
            # Note: EmbeddingBag handles empty bags but good to have at least one token?
            # actually EmbeddingBag with empty bad returns zeros which is fine.
            indices_list.append(torch.LongTensor(idxs))
        return indices_list
    
    def get_collate_fn(self):
        # Needed for DataLoader
        def collate(batch):
            # Batch is list of tuples (dense, text_indices, y) or (dense, text_indices)
            has_y = len(batch[0]) > 2
            
            dense_list = [item[0] for item in batch]
            text_list = [item[1] for item in batch]
            
            dense_tensor = torch.stack(dense_list)
            
            # Pack text for EmbeddingBag
            # We need one flat tensor of indices and one tensor of offsets
            offsets = [0] + [len(entry) for entry in text_list]
            offsets = torch.tensor(offsets[:-1]).long().cumsum(dim=0)
            text_tensor = torch.cat(text_list).long()
            
            if has_y:
                y_list = [item[2] for item in batch]
                y_tensor = torch.stack(y_list)
                return dense_tensor, (text_tensor, offsets), y_tensor
            else:
                return dense_tensor, (text_tensor, offsets)
        return collate

# --- Uplift Model Class ---

class UpliftModel:
    def __init__(self, model_type="catboost_t_learner", random_state=42):
        self.model_type = model_type
        self.random_state = random_state
        self.models = {}
        self.feature_names = None
        self.scaler = StandardScaler()
        self.tokenizer = None
        self.text_col = 'web_title_sequence'
        
    def fit(self, X, y, treatment):
        # Check for text column
        has_text = self.text_col in X.columns
        
        self.feature_names = [c for c in X.columns if c != self.text_col]
        
        if self.model_type == "logistic_s_learner":
            self._fit_s_learner(X[self.feature_names], y, treatment)
        elif self.model_type == "catboost_t_learner":
            self._fit_t_learner(X[self.feature_names], y, treatment)
        elif self.model_type == "nn_t_learner":
            self._fit_nn_t_learner(X[self.feature_names], y, treatment)
        elif self.model_type == "nn_embedding_t_learner":
             if not has_text:
                 raise ValueError("Data must have 'web_title_sequence' for embedding model.")
             self._fit_nn_embedding_t_learner(X, y, treatment)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
            
    def predict_uplift(self, X):
         # Returns uplift score
         if self.model_type == "logistic_s_learner":
             return self._predict_s_learner(X[self.feature_names])
         elif self.model_type == "catboost_t_learner":
             return self._predict_t_learner(X[self.feature_names])
         elif self.model_type == "nn_t_learner":
             return self._predict_nn_t_learner(X[self.feature_names])
         elif self.model_type == "nn_embedding_t_learner":
             return self._predict_nn_embedding_t_learner(X)
    
    def predict_uplift_risk_weighted(self, X):
        """
        Predict risk-weighted uplift score.
        
        Formula: risk_weighted_uplift = P(Churn|Control) × [P(Churn|Control) - P(Churn|Treatment)]
                                      = churn_risk × treatment_effect
        
        This prioritizes members who are:
        1. High risk of churning (need intervention)
        2. Responsive to outreach (intervention works)
        
        Returns:
            risk_weighted_uplift: Higher scores = better targets for outreach
        """
        if self.model_type == "logistic_s_learner":
            return self._predict_s_learner_risk_weighted(X[self.feature_names])
        elif self.model_type == "catboost_t_learner":
            return self._predict_t_learner_risk_weighted(X[self.feature_names])
        elif self.model_type == "nn_t_learner":
            return self._predict_nn_t_learner_risk_weighted(X[self.feature_names])
        elif self.model_type == "nn_embedding_t_learner":
            return self._predict_nn_embedding_t_learner_risk_weighted(X)
         
    # --- Implementations ---

    def _fit_s_learner(self, X, y, treatment):
        logger.info("Training Logistic S-Learner...")
        # Simple interaction terms
        X_aug = X.copy()
        X_aug['treatment'] = treatment
        # Only interact with numericals to keep it simple/fast
        # Or just keep treatment as feature
        self.models['main'] = LogisticRegression(max_iter=1000, random_state=self.random_state)
        self.models['main'].fit(X_aug, y)
        
    def _predict_s_learner(self, X):
        X0 = X.copy(); X0['treatment'] = 0
        X1 = X.copy(); X1['treatment'] = 1
        return self.models['main'].predict_proba(X0)[:, 1] - self.models['main'].predict_proba(X1)[:, 1]
    
    def _predict_s_learner_risk_weighted(self, X):
        X0 = X.copy(); X0['treatment'] = 0
        X1 = X.copy(); X1['treatment'] = 1
        p0 = self.models['main'].predict_proba(X0)[:, 1]  # Churn risk without treatment
        p1 = self.models['main'].predict_proba(X1)[:, 1]  # Churn risk with treatment
        treatment_effect = p0 - p1
        return p0 * treatment_effect  # Risk-weighted uplift

    def _fit_t_learner(self, X, y, treatment):
        logger.info("Training CatBoost T-Learner...")
        self.models['control'] = CatBoostClassifier(iterations=300, depth=4, verbose=0, random_seed=self.random_state)
        self.models['treatment'] = CatBoostClassifier(iterations=300, depth=4, verbose=0, random_seed=self.random_state)
        
        self.models['control'].fit(X[treatment==0], y[treatment==0])
        self.models['treatment'].fit(X[treatment==1], y[treatment==1])
        
    def _predict_t_learner(self, X):
        p0 = self.models['control'].predict_proba(X)[:, 1]
        p1 = self.models['treatment'].predict_proba(X)[:, 1]
        return p0 - p1 # Churn reduction = P(Churn|Ctrl) - P(Churn|Trt). Positive is good.
    
    def _predict_t_learner_risk_weighted(self, X):
        p0 = self.models['control'].predict_proba(X)[:, 1]  # Churn risk without treatment
        p1 = self.models['treatment'].predict_proba(X)[:, 1]  # Churn risk with treatment
        treatment_effect = p0 - p1
        return p0 * treatment_effect  # Risk-weighted uplift

    def _fit_nn_t_learner(self, X, y, treatment):
        logger.info("Training Neural Network T-Learner (Simple MLP)...")
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        torch.manual_seed(self.random_state)
        
        self.models['control'] = self._train_single_nn(X_scaled[treatment==0], y[treatment==0])
        self.models['treatment'] = self._train_single_nn(X_scaled[treatment==1], y[treatment==1])
        
    def _train_single_nn(self, X_arr, y_arr, epochs=30):
        if len(X_arr) == 0: return None
        X_t = torch.FloatTensor(X_arr)
        y_t = torch.FloatTensor(y_arr.values).reshape(-1, 1)
        
        model = SimpleNN(X_arr.shape[1])
        optimizer = optim.Adam(model.parameters(), lr=0.005)
        criterion = nn.BCELoss()
        
        dataset = TensorDataset(X_t, y_t)
        # Small batch size for better updates
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        model.train()
        for epoch in range(epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
        return model

    def _predict_nn_t_learner(self, X):
        X_scaled = self.scaler.transform(X)
        X_t = torch.FloatTensor(X_scaled)
        
        self.models['control'].eval()
        self.models['treatment'].eval()
        
        with torch.no_grad():
            p0 = self.models['control'](X_t).numpy().flatten()
            p1 = self.models['treatment'](X_t).numpy().flatten()
        return p0 - p1
    
    def _predict_nn_t_learner_risk_weighted(self, X):
        X_scaled = self.scaler.transform(X)
        X_t = torch.FloatTensor(X_scaled)
        
        self.models['control'].eval()
        self.models['treatment'].eval()
        
        with torch.no_grad():
            p0 = self.models['control'](X_t).numpy().flatten()
            p1 = self.models['treatment'](X_t).numpy().flatten()
        treatment_effect = p0 - p1
        return p0 * treatment_effect  # Risk-weighted uplift

    def _fit_nn_embedding_t_learner(self, X, y, treatment):
        logger.info("Training Neural Network T-Learner with User Embeddings...")
        
        # 1. Prepare Text
        self.tokenizer = TextTokenizer(vocab_size=200) # Small vocab given defined categories but safe
        self.tokenizer.fit(X[self.text_col])
        X_text_indices = self.tokenizer.transform(X[self.text_col])
        
        # 2. Prepare Dense
        X_dense = X[self.feature_names]
        X_scaled = self.scaler.fit_transform(X_dense)
        X_dense_t = [torch.FloatTensor(r) for r in X_scaled]
        
        # 3. Split by treatment (Need to handle indices carefully)
        # We zip everything then filter
        # It's better to use boolean indexing on arrays/lists
        mask_0 = (treatment == 0).values
        mask_1 = (treatment == 1).values
        
        # Control Data
        c_dense = [x for x, m in zip(X_dense_t, mask_0) if m]
        c_text = [x for x, m in zip(X_text_indices, mask_0) if m]
        c_y = torch.FloatTensor(y[mask_0].values).reshape(-1, 1)
        
        # Treated Data
        t_dense = [x for x, m in zip(X_dense_t, mask_1) if m]
        t_text = [x for x, m in zip(X_text_indices, mask_1) if m]
        t_y = torch.FloatTensor(y[mask_1].values).reshape(-1, 1)
        
        torch.manual_seed(self.random_state)
        
        self.models['control'] = self._train_embedding_nn(c_dense, c_text, c_y)
        self.models['treatment'] = self._train_embedding_nn(t_dense, t_text, t_y)

    def _train_embedding_nn(self, dense_list, text_list, y_tensor, epochs=30):
        if len(dense_list) == 0: return None
        
        # Custom Dataset
        # We pass lists to DataLoader and use custom collate
        dataset = list(zip(dense_list, text_list, y_tensor))
        collate_fn = self.tokenizer.get_collate_fn()
        loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
        
        input_dim = dense_list[0].shape[0]
        vocab_size = len(self.tokenizer.word2idx) + 1
        model = EmbeddingNN(dense_dim=input_dim, vocab_size=vocab_size, embed_dim=8)
        
        optimizer = optim.Adam(model.parameters(), lr=0.005)
        criterion = nn.BCELoss()
        
        model.train()
        for epoch in range(epochs):
            for b_dense, b_text, b_y in loader:
                optimizer.zero_grad()
                out = model(b_dense, b_text)
                loss = criterion(out, b_y)
                loss.backward()
                optimizer.step()
        return model

    def _predict_nn_embedding_t_learner(self, X):
        # Prepare Data
        X_dense = X[self.feature_names]
        X_scaled = self.scaler.transform(X_dense)
        X_dense_t = [torch.FloatTensor(r) for r in X_scaled]
        
        X_text_indices = self.tokenizer.transform(X[self.text_col])
        
        # Create a single batch (or handle batching if large)
        # For prediction, we can just pass full tensors if memory allows, 
        # but EmbeddingBag structure requires offsets. Let's use DataLoader with no shuffle.
        
        dataset = list(zip(X_dense_t, X_text_indices))
        collate_fn = self.tokenizer.get_collate_fn()
        loader = DataLoader(dataset, batch_size=256, shuffle=False, collate_fn=collate_fn)
        
        self.models['control'].eval()
        self.models['treatment'].eval()
        
        p0_list = []
        p1_list = []
        
        with torch.no_grad():
            for b_dense, b_text in loader:
                p0_list.append(self.models['control'](b_dense, b_text).numpy().flatten())
                p1_list.append(self.models['treatment'](b_dense, b_text).numpy().flatten())
                
        p0 = np.concatenate(p0_list)
        p1 = np.concatenate(p1_list)
        
        return p0 - p1
    
    def _predict_nn_embedding_t_learner_risk_weighted(self, X):
        # Prepare Data
        X_dense = X[self.feature_names]
        X_scaled = self.scaler.transform(X_dense)
        X_dense_t = [torch.FloatTensor(r) for r in X_scaled]
        
        X_text_indices = self.tokenizer.transform(X[self.text_col])
        
        dataset = list(zip(X_dense_t, X_text_indices))
        collate_fn = self.tokenizer.get_collate_fn()
        loader = DataLoader(dataset, batch_size=256, shuffle=False, collate_fn=collate_fn)
        
        self.models['control'].eval()
        self.models['treatment'].eval()
        
        p0_list = []
        p1_list = []
        
        with torch.no_grad():
            for b_dense, b_text in loader:
                p0_list.append(self.models['control'](b_dense, b_text).numpy().flatten())
                p1_list.append(self.models['treatment'](b_dense, b_text).numpy().flatten())
                
        p0 = np.concatenate(p0_list)
        p1 = np.concatenate(p1_list)
        treatment_effect = p0 - p1
        
        return p0 * treatment_effect  # Risk-weighted uplift

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
            
    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
