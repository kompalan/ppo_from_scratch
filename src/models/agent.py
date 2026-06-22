import torch
from typing import Any
from torch import nn

class Agent(nn.Module):
    
    def __init__(self, state_dim, action_dim):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.hidden_dim = self.state_dim * 2

        self.backbone = nn.Sequential(
            nn.Linear(state_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        
        
        self.policy_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, action_dim)
        )
        
        
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1)
        )
        
    def forward(self, state: torch.Tensor) -> tuple[torch.distributions.Categorical, torch.Tensor, torch.Tensor, torch.Tensor]:
        policy = self.policy_head(self.backbone(state))
        value = self.value_head(self.backbone(state))
        
        actions = torch.distributions.Categorical(logits=policy)
        sampled_action = actions.sample()
        
        return actions, sampled_action, actions.log_prob(sampled_action), value
        