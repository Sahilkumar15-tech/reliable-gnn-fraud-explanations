"""
Models & Loss Functions Module.
Implements GraphSAGE GNN, Tabular Baselines, and Imbalance Losses (C0, C1, C2).
"""

from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# Optional PyTorch & PyG
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import SAGEConv
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ==========================================
# 1. Imbalance-Correction Loss Functions
# ==========================================

if TORCH_AVAILABLE:
    class WeightedBCELoss(nn.BCEWithLogitsLoss):
        """
        Condition C1: Class-Weighted Binary Cross-Entropy.
        Scales false negatives on the minority illicit class by pos_weight.
        pos_weight must be computed dynamically from the training split only.
        """
        def __init__(self, pos_weight: Optional[Union[float, torch.Tensor]] = None, device: Optional[Any] = None):
            if pos_weight is None:
                raise ValueError(
                    "pos_weight must be explicitly provided (dynamically computed from the training split)."
                )
            if not isinstance(pos_weight, torch.Tensor):
                pos_weight = torch.tensor([pos_weight], dtype=torch.float32)
            if device is not None:
                pos_weight = pos_weight.to(device)
            super().__init__(pos_weight=pos_weight)

    class FocalLoss(nn.Module):
        """
        Condition C2: Binary Focal Loss.
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
        Down-weights easy majority examples to focus gradients on hard minority frauds.
        """
        def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
            super().__init__()
            if not np.isfinite(alpha) or not 0 <= alpha <= 1:
                raise ValueError("alpha must be finite and within [0, 1]")
            if not np.isfinite(gamma) or gamma < 0:
                raise ValueError("gamma must be finite and nonnegative")
            if reduction not in {"mean", "sum", "none"}:
                raise ValueError("reduction must be mean, sum or none")
            self.alpha = alpha
            self.gamma = gamma
            self.reduction = reduction

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            targets = targets.float().view(-1)
            logits = logits.view(-1)
            
            bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            probs = torch.sigmoid(logits)
            p_t = targets * probs + (1.0 - targets) * (1.0 - probs)
            alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
            
            focal_weight = alpha_t * torch.pow((1.0 - p_t), self.gamma)
            loss = focal_weight * bce_loss

            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            return loss

else:
    class WeightedBCELoss:
        def __init__(self, pos_weight: Optional[float] = None):
            if pos_weight is None:
                raise ValueError("pos_weight must be explicitly provided.")
            self.pos_weight = pos_weight

    class FocalLoss:
        def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
            self.alpha = alpha
            self.gamma = gamma


def get_loss_criterion(
    condition_key: str,
    pos_weight: Optional[Union[float, Any]] = None,
    device: Optional[Any] = None
) -> Any:
    """
    Factory function to retrieve loss criterion for C0, C1, or C2.
    For C1, pos_weight must be dynamically supplied from training split.
    """
    if not TORCH_AVAILABLE:
        return None
        
    if condition_key == "C0":
        return nn.BCEWithLogitsLoss()
    elif condition_key == "C1":
        if pos_weight is None:
            raise ValueError("C1 requires pos_weight dynamically computed from training data.")
        return WeightedBCELoss(pos_weight=pos_weight, device=device)
    elif condition_key == "C2":
        return FocalLoss(alpha=0.75, gamma=2.0)
    else:
        raise ValueError(f"Unknown condition: {condition_key}. Choose C0, C1, or C2.")


# ==========================================
# 2. GraphSAGE Architecture
# ==========================================

if TORCH_AVAILABLE:
    class GraphSAGEClassifier(nn.Module):
        """
        2-Layer GraphSAGE Network.
        165 node features -> SAGEConv(165, hidden) -> ReLU -> Dropout -> SAGEConv(hidden, 1) -> Logits
        """
        def __init__(
            self,
            in_channels: int = 165,
            hidden_channels: int = 128,
            out_channels: int = 1,
            dropout: float = 0.3,
            aggr: str = "mean"
        ):
            super().__init__()
            self.conv1 = SAGEConv(in_channels, hidden_channels, aggr=aggr)
            self.conv2 = SAGEConv(hidden_channels, out_channels, aggr=aggr)
            self.dropout = dropout

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.conv2(x, edge_index)
            return x

        def predict_proba(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            self.eval()
            with torch.no_grad():
                logits = self.forward(x, edge_index)
                return torch.sigmoid(logits)

else:
    class GraphSAGEClassifier:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch and PyG are required to instantiate GraphSAGEClassifier.")


# ==========================================
# 3. Tabular Non-Graph Baselines
# ==========================================

def get_random_forest_baseline(
    class_weight: Optional[Union[str, dict]] = None,
    random_state: int = 42,
    **kwargs
) -> RandomForestClassifier:
    defaults = {
        "n_estimators": 100,
        "max_depth": 15,
        "class_weight": class_weight,
        "random_state": random_state,
        "n_jobs": -1
    }
    defaults.update(kwargs)
    return RandomForestClassifier(**defaults)


def get_logistic_regression_baseline(
    class_weight: Optional[Union[str, dict]] = None,
    random_state: int = 42,
    **kwargs
) -> LogisticRegression:
    defaults = {
        "max_iter": 1000,
        "class_weight": class_weight,
        "random_state": random_state,
        "solver": "lbfgs"
    }
    defaults.update(kwargs)
    return LogisticRegression(**defaults)


def get_mlp_baseline(random_state: int = 42, **kwargs) -> MLPClassifier:
    defaults = {"hidden_layer_sizes": (128, 64), "max_iter": 100, "random_state": random_state}
    defaults.update(kwargs)
    return MLPClassifier(**defaults)
