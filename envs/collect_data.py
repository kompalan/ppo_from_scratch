import gymnasium as gym
from gymnasium.vector import VectorEnv
import torch
from torch import nn
from typing import Any

def collect_target_values(rewards: torch.Tensor) -> torch.Tensor:
    rewards = rewards.squeeze(-1)
    cumulative_reward = []
    
    for reward in list(rewards.chunk(rewards.shape[1], dim=-1))[::-1]:
        if len(cumulative_reward) == 0:
            cumulative_reward.append(reward)
        else:
            cumulative_reward.append(cumulative_reward[-1] + reward)
         
    return torch.stack(cumulative_reward, dim=1)
            
    
def collect_advantages(rewards: torch.Tensor, predicted_values: torch.Tensor, value_model: nn.Module) -> torch.Tensor:
    rewards = rewards.squeeze(-1)
    advantages = []
    
    return torch.stack(advantages, dim=-1)

def collect_rollouts(
    envs: VectorEnv[Any, Any, Any], 
    policy: nn.Module, 
    value: nn.Module, 
    n_timesteps: int = 200
):
    observations = []
    actions = []
    rewards = []
    
    state, info = envs.reset(seed=12701)

    for _ in range(n_timesteps):
        observations.append(torch.tensor(state))
        
        # Takes a N,state_dim state, and returns a N,action_dim response
        action = policy(observations[-1])
        actions.append(action.detach().clone())
        
        # step (transition) through the environment with the action
        # receiving the next observation, reward and if the episode has terminated or truncated
        new_state, reward, terminated, truncated, info = envs.step(
            torch.argmax(actions[-1], dim=-1).detach().cpu().numpy()
        )
        
        # Cut the episode off early if we terminate or truncate
        if any(terminated) or any(truncated):
            break
        
        state = new_state
        rewards.append(torch.tensor(reward).unsqueeze(0).T)
    
    envs.close()
    
    rewards.insert(0, torch.zeros_like(rewards[-1]))
    
    # Stack list of rewards, actions, and observations to make a
    # (batch, T, M) tensor, where T is the timesteps and M is the 
    # dimension of the data.
    rewards = torch.stack(rewards, dim=1)
    actions = torch.stack(actions, dim=1)
    observations = torch.stack(observations, dim=1)
    
    target_values = collect_target_values(rewards)
    predicted_values = value(observations)
    
    # Give back (batch_dim, state_dim), (batch_dim, action_dim), (batch_dim, 1) tensors
    # containing information about the policy acting in the current environment.
    return observations, actions, rewards, predicted_values, target_values
