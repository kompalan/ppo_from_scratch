import torch
from torch import nn

class ValueEstimator(nn.Module):
    
    def __init__(self, state_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim if hidden_dim else state_dim * 2
        
        self.value_predictor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, state: torch.Tensor):
        return self.value_predictor(state).squeeze(0)
