import torch
from torch import nn

class Policy(nn.Module):
    
    def __init__(self, state_dim, action_dim):
        super().__init__()
        
        hidden_dim = state_dim * 2
        
        self.policy = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(-1)
        )
        
    def forward(self, state):
        return self.policy(state)
    
    