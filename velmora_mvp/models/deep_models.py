"""
Models Module - Velmora MVP
Deep Conditional Demand Network and Transfer Learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import numpy as np


class SupplyEncoder(nn.Module):
    """Encode supply features"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.2):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        self.output_dim = prev_dim
    
    def forward(self, x):
        return self.encoder(x)


class LiquidityEncoder(nn.Module):
    """Encode liquidity features"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.2):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        self.output_dim = prev_dim
    
    def forward(self, x):
        return self.encoder(x)


class BehaviorEncoder(nn.Module):
    """Encode behavioral features"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.2):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        self.output_dim = prev_dim
    
    def forward(self, x):
        return self.encoder(x)


class GatedInteractionLayer(nn.Module):
    """Gated interaction between encoded features"""
    
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        self.transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh()
        )
    
    def forward(self, x):
        gate = self.gate(x)
        transform = self.transform(x)
        return gate * transform


class DeepConditionalDemandNetwork(nn.Module):
    """
    Deep Conditional Demand Network for DAR prediction
    Q(P | ΔS, B, L, R)
    """
    
    def __init__(self, 
                 supply_dim: int,
                 liquidity_dim: int,
                 behavior_dim: int,
                 regime_dim: int,
                 config: Dict):
        super().__init__()
        
        # Encoders
        self.supply_encoder = SupplyEncoder(
            supply_dim,
            config['supply_encoder']['hidden_dims'],
            config['supply_encoder']['dropout']
        )
        
        self.liquidity_encoder = LiquidityEncoder(
            liquidity_dim,
            config['liquidity_encoder']['hidden_dims'],
            config['liquidity_encoder']['dropout']
        )
        
        self.behavior_encoder = BehaviorEncoder(
            behavior_dim,
            config['behavior_encoder']['hidden_dims'],
            config['behavior_encoder']['dropout']
        )
        
        # Regime embedding
        self.regime_embedding = nn.Linear(regime_dim, 32)
        
        # Price embedding
        self.price_embedding = nn.Linear(1, 16)
        
        # Interaction layer
        total_dim = (self.supply_encoder.output_dim + 
                    self.liquidity_encoder.output_dim + 
                    self.behavior_encoder.output_dim + 
                    32 + 16)
        
        self.gated_interaction = GatedInteractionLayer(total_dim, 128)
        
        # Final prediction layers
        hidden_dims = config['interaction_layer']['hidden_dims']
        dropout = config['interaction_layer']['dropout']
        
        layers = []
        prev_dim = 128
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        self.predictor = nn.Sequential(*layers)
    
    def forward(self, supply, liquidity, behavior, regime, price):
        # Encode each feature group
        supply_enc = self.supply_encoder(supply)
        liquidity_enc = self.liquidity_encoder(liquidity)
        behavior_enc = self.behavior_encoder(behavior)
        regime_enc = F.relu(self.regime_embedding(regime))
        price_enc = F.relu(self.price_embedding(price))
        
        # Concatenate all encodings
        combined = torch.cat([
            supply_enc, 
            liquidity_enc, 
            behavior_enc, 
            regime_enc, 
            price_enc
        ], dim=1)
        
        # Gated interaction
        interaction = self.gated_interaction(combined)
        
        # Predict DAR
        dar = self.predictor(interaction)
        
        # Apply softplus to ensure non-negativity
        dar = F.softplus(dar)
        
        return dar


class TransferLearningModel(nn.Module):
    """
    Transfer learning wrapper for adapting global bond models to Kazakhstan
    """
    
    def __init__(self, base_model: nn.Module, freeze_layers: int = 2):
        super().__init__()
        
        self.base_model = base_model
        
        # Freeze early layers for transfer learning
        modules = list(base_model.children())
        for i, module in enumerate(modules):
            if i < freeze_layers:
                for param in module.parameters():
                    param.requires_grad = False
        
        # Add adaptation layer
        self.adaptation = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    
    def forward(self, *args, **kwargs):
        base_output = self.base_model(*args, **kwargs)
        adapted_output = base_output + self.adaptation(torch.ones_like(base_output))
        return adapted_output
    
    def unfreeze_all(self):
        """Unfreeze all layers for fine-tuning"""
        for param in self.base_model.parameters():
            param.requires_grad = True


class MonotonicConstraintLoss(nn.Module):
    """
    Custom loss enforcing monotonicity constraints
    """
    
    def __init__(self, lambda_monotonic: float = 0.1):
        super().__init__()
        self.lambda_monotonic = lambda_monotonic
    
    def forward(self, predictions, targets, features):
        # Base MAE loss
        mae_loss = F.l1_loss(predictions, targets)
        
        # Monotonicity penalty (simplified - would need proper implementation)
        # This is a placeholder showing the concept
        monotonic_penalty = torch.tensor(0.0, device=predictions.device)
        
        total_loss = mae_loss + self.lambda_monotonic * monotonic_penalty
        
        return total_loss, mae_loss, monotonic_penalty


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple models for robust predictions
    """
    
    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)
    
    def forward(self, *args, **kwargs):
        predictions = []
        
        for model in self.models:
            pred = model(*args, **kwargs)
            predictions.append(pred)
        
        # Average predictions
        ensemble_pred = torch.stack(predictions).mean(dim=0)
        
        return ensemble_pred
    
    def predict_with_uncertainty(self, *args, **kwargs):
        """Get predictions with uncertainty estimates"""
        predictions = []
        
        for model in self.models:
            pred = model(*args, **kwargs)
            predictions.append(pred.detach().cpu().numpy())
        
        predictions = np.array(predictions)
        
        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)
        
        return mean_pred, std_pred


def create_model(config: Dict, feature_dims: Dict) -> nn.Module:
    """
    Factory function to create model from config
    """
    model = DeepConditionalDemandNetwork(
        supply_dim=feature_dims['supply'],
        liquidity_dim=feature_dims['liquidity'],
        behavior_dim=feature_dims['behavior'],
        regime_dim=feature_dims['regime'],
        config=config['models']['deep_net']
    )
    
    return model


if __name__ == "__main__":
    # Test model creation
    config = {
        'models': {
            'deep_net': {
                'supply_encoder': {'hidden_dims': [64, 32], 'dropout': 0.2},
                'liquidity_encoder': {'hidden_dims': [64, 32], 'dropout': 0.2},
                'behavior_encoder': {'hidden_dims': [64, 32], 'dropout': 0.2},
                'interaction_layer': {'hidden_dims': [128, 64, 32], 'dropout': 0.3}
            }
        }
    }
    
    feature_dims = {
        'supply': 4,
        'liquidity': 5,
        'behavior': 4,
        'regime': 4
    }
    
    model = create_model(config, feature_dims)
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
