import torch
from typing import Any
from torch import nn

class Agent(nn.Module):
    
    def __init__(self, state_dim, action_dim, device):
        super().__init__()

        self.device = device
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.hidden_dim = 64

        self.actor = nn.Sequential(
            nn.Linear(state_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, action_dim)
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1)
        )
        
    def forward(self, state: torch.Tensor) -> tuple[torch.distributions.Categorical, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        policy = self.actor(state).to(self.device)
        value = self.critic(state).to(self.device)
        
        actions = torch.distributions.Categorical(logits=policy)
        sampled_action = actions.sample()
        
        return actions, sampled_action, actions.log_prob(sampled_action), value, actions.entropy().mean()
        