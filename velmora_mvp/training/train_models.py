"""
Training Module - Velmora MVP
Train LightGBM baseline and Deep Conditional Demand Network
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import lightgbm as lgb
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
import yaml
import joblib
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.append('..')
from models.deep_models import (
    create_model, MonotonicConstraintLoss, EnsembleModel
)


class BondDemandDataset(Dataset):
    """PyTorch dataset for bond demand data"""
    
    def __init__(self, df: pd.DataFrame, feature_groups: Dict[str, List[str]]):
        self.df = df
        self.feature_groups = feature_groups
        
        # Extract target
        self.targets = torch.FloatTensor(df['dar'].values).unsqueeze(1)
        
        # Extract feature groups
        self.supply = torch.FloatTensor(
            df[feature_groups['supply']].values
        )
        
        self.liquidity = torch.FloatTensor(
            df[feature_groups['liquidity']].values
        )
        
        self.behavior = torch.FloatTensor(
            df[feature_groups['behavior']].values
        )
        
        self.regime = torch.FloatTensor(
            df[feature_groups['regime']].values
        )
        
        self.price = torch.FloatTensor(
            df[['price_offset']].values
        )
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        return {
            'supply': self.supply[idx],
            'liquidity': self.liquidity[idx],
            'behavior': self.behavior[idx],
            'regime': self.regime[idx],
            'price': self.price[idx],
            'target': self.targets[idx]
        }


class BondDemandTrainer:
    """
    Trainer for bond demand absorption models
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.training_config = self.config['training']
        self.model_config = self.config['models']
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
    
    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train/val/test
        """
        print("Preparing data splits...")
        
        # Split by events to avoid leakage
        events = df['event_id'].unique()
        
        train_events, temp_events = train_test_split(
            events, 
            test_size=self.training_config['validation_split'] + self.training_config['test_split'],
            random_state=self.training_config['random_seed']
        )
        
        val_size = self.training_config['validation_split'] / (
            self.training_config['validation_split'] + self.training_config['test_split']
        )
        
        val_events, test_events = train_test_split(
            temp_events,
            test_size=1-val_size,
            random_state=self.training_config['random_seed']
        )
        
        train_df = df[df['event_id'].isin(train_events)]
        val_df = df[df['event_id'].isin(val_events)]
        test_df = df[df['event_id'].isin(test_events)]
        
        print(f"Train: {len(train_df)} samples ({len(train_events)} events)")
        print(f"Val: {len(val_df)} samples ({len(val_events)} events)")
        print(f"Test: {len(test_df)} samples ({len(test_events)} events)")
        
        return train_df, val_df, test_df
    
    def train_lightgbm(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                      features: List[str]) -> lgb.Booster:
        """
        Train LightGBM baseline model
        """
        print("\n" + "="*60)
        print("TRAINING LIGHTGBM BASELINE")
        print("="*60 + "\n")
        
        X_train = train_df[features]
        y_train = train_df['dar']
        
        X_val = val_df[features]
        y_val = val_df['dar']
        
        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Train model
        params = self.model_config['lightgbm'].copy()
        
        # Convert monotone constraints to feature-indexed format
        monotone_constraints_list = [0] * len(features)
        if 'monotone_constraints' in params:
            mc = params.pop('monotone_constraints')
            for feat, constraint in mc.items():
                if feat in features:
                    idx = features.index(feat)
                    monotone_constraints_list[idx] = constraint
        
        params['monotone_constraints'] = monotone_constraints_list
        
        model = lgb.train(
            params,
            train_data,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            callbacks=[lgb.early_stopping(params.get('early_stopping_rounds', 50))]
        )
        
        # Evaluate
        y_pred = model.predict(X_val)
        mae = mean_absolute_error(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        
        print(f"\nValidation Metrics:")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        
        # Feature importance
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 10 Features:")
        print(importance_df.head(10).to_string(index=False))
        
        return model
    
    def train_deep_model(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                        feature_groups: Dict[str, List[str]], 
                        epochs: int = 100) -> nn.Module:
        """
        Train Deep Conditional Demand Network
        """
        print("\n" + "="*60)
        print("TRAINING DEEP CONDITIONAL DEMAND NETWORK")
        print("="*60 + "\n")
        
        # Create datasets
        train_dataset = BondDemandDataset(train_df, feature_groups)
        val_dataset = BondDemandDataset(val_df, feature_groups)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.model_config['deep_net']['training']['batch_size'],
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.model_config['deep_net']['training']['batch_size'],
            shuffle=False
        )
        
        # Create model
        feature_dims = {
            'supply': len(feature_groups['supply']),
            'liquidity': len(feature_groups['liquidity']),
            'behavior': len(feature_groups['behavior']),
            'regime': len(feature_groups['regime'])
        }
        
        model = create_model(self.config, feature_dims).to(self.device)
        
        # Loss and optimizer
        criterion = MonotonicConstraintLoss(
            lambda_monotonic=self.training_config['loss_weights']['lambda_monotonic']
        )
        
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.model_config['deep_net']['optimizer']['lr'],
            weight_decay=self.model_config['deep_net']['optimizer']['weight_decay']
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=self.model_config['deep_net']['scheduler']['patience'],
            factor=self.model_config['deep_net']['scheduler']['factor']
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Train
            model.train()
            train_loss = 0.0
            
            for batch in train_loader:
                supply = batch['supply'].to(self.device)
                liquidity = batch['liquidity'].to(self.device)
                behavior = batch['behavior'].to(self.device)
                regime = batch['regime'].to(self.device)
                price = batch['price'].to(self.device)
                target = batch['target'].to(self.device)
                
                optimizer.zero_grad()
                
                output = model(supply, liquidity, behavior, regime, price)
                loss, mae_loss, mono_loss = criterion(output, target, None)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validate
            model.eval()
            val_loss = 0.0
            val_mae = 0.0
            
            with torch.no_grad():
                for batch in val_loader:
                    supply = batch['supply'].to(self.device)
                    liquidity = batch['liquidity'].to(self.device)
                    behavior = batch['behavior'].to(self.device)
                    regime = batch['regime'].to(self.device)
                    price = batch['price'].to(self.device)
                    target = batch['target'].to(self.device)
                    
                    output = model(supply, liquidity, behavior, regime, price)
                    loss, mae_loss, mono_loss = criterion(output, target, None)
                    
                    val_loss += loss.item()
                    val_mae += mae_loss.item()
            
            val_loss /= len(val_loader)
            val_mae /= len(val_loader)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, "
                      f"Val Loss: {val_loss:.4f}, "
                      f"Val MAE: {val_mae:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), 'models/best_deep_model.pt')
            else:
                patience_counter += 1
                if patience_counter >= self.model_config['deep_net']['training']['early_stopping']:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        model.load_state_dict(torch.load('models/best_deep_model.pt'))
        
        print(f"\nBest Validation Loss: {best_val_loss:.4f}")
        
        return model
    
    def evaluate_model(self, model, test_df: pd.DataFrame, 
                      feature_groups: Dict[str, List[str]],
                      model_type: str = 'deep') -> Dict[str, float]:
        """
        Evaluate model performance
        """
        print(f"\nEvaluating {model_type} model on test set...")
        
        if model_type == 'deep':
            test_dataset = BondDemandDataset(test_df, feature_groups)
            test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
            
            model.eval()
            predictions = []
            actuals = []
            
            with torch.no_grad():
                for batch in test_loader:
                    supply = batch['supply'].to(self.device)
                    liquidity = batch['liquidity'].to(self.device)
                    behavior = batch['behavior'].to(self.device)
                    regime = batch['regime'].to(self.device)
                    price = batch['price'].to(self.device)
                    target = batch['target'].to(self.device)
                    
                    output = model(supply, liquidity, behavior, regime, price)
                    
                    predictions.extend(output.cpu().numpy().flatten())
                    actuals.extend(target.cpu().numpy().flatten())
            
            predictions = np.array(predictions)
            actuals = np.array(actuals)
        
        else:  # lightgbm
            features = (feature_groups['supply'] + feature_groups['liquidity'] + 
                       feature_groups['behavior'] + feature_groups['regime'] + 
                       ['price_offset'])
            predictions = model.predict(test_df[features])
            actuals = test_df['dar'].values
        
        # Compute metrics
        mae = mean_absolute_error(actuals, predictions)
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        mape = np.mean(np.abs((actuals - predictions) / (actuals + 1e-6))) * 100
        
        # Rank IC (Spearman correlation)
        from scipy.stats import spearmanr
        rank_ic, _ = spearmanr(actuals, predictions)
        
        # Failure prediction (DAR < 1)
        prob_failure_actual = (actuals < 1.0).mean()
        prob_failure_pred = (predictions < 1.0).mean()
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'rank_ic': rank_ic,
            'prob_failure_actual': prob_failure_actual,
            'prob_failure_pred': prob_failure_pred
        }
        
        print(f"\nTest Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        return metrics


if __name__ == "__main__":
    # Load data
    df = pd.read_csv("../data/processed/modeling_dataset.csv")
    
    # Define feature groups
    feature_groups = {
        'supply': ['issuance_size_pct', 'unlocked_float_pct', 
                  'days_since_last_issuance', 'concentration_ratio'],
        'liquidity': ['turnover', 'amihud_illiquidity', 'bid_ask_spread',
                     'volume_elasticity', 'price_impact'],
        'behavior': ['sentiment_delta', 'retail_attention', 
                    'sentiment_elasticity', 'attention_spike'],
        'regime': ['volatility_regime', 'interest_rate_level',
                  'fx_volatility', 'market_stress_index']
    }
    
    # Initialize trainer
    trainer = BondDemandTrainer("../config.yaml")
    
    # Prepare data
    train_df, val_df, test_df = trainer.prepare_data(df)
    
    # Train LightGBM
    features = (feature_groups['supply'] + feature_groups['liquidity'] + 
               feature_groups['behavior'] + feature_groups['regime'] + 
               ['price_offset'])
    lgb_model = trainer.train_lightgbm(train_df, val_df, features)
    
    # Train Deep Model
    deep_model = trainer.train_deep_model(train_df, val_df, feature_groups, epochs=100)
    
    # Evaluate
    lgb_metrics = trainer.evaluate_model(lgb_model, test_df, feature_groups, 'lightgbm')
    deep_metrics = trainer.evaluate_model(deep_model, test_df, feature_groups, 'deep')
    
    # Save models
    joblib.dump(lgb_model, '../models/lightgbm_model.pkl')
    torch.save(deep_model.state_dict(), '../models/deep_model.pt')
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
