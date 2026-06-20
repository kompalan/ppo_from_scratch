import gymnasium as gym
from gymnasium.vector import VectorEnv
import torch
from torch import nn
from typing import Any

def collect_target_values(rewards: torch.Tensor, gamma=0.99) -> torch.Tensor:
    returns = torch.zeros_like(rewards)
    _, T, _ = rewards.shape
    
    returns[:, -1] = rewards[:, -1]
    
    for i in range(T-2, -1, -1):
        returns[:, i] = rewards[:, i] + gamma * returns[:, i+1]
    
    return returns.reshape_as(rewards)
    
def collect_advantages(rewards: torch.Tensor, predicted_values: torch.Tensor, gamma: float=0.99, lmbda: float=1.0) -> torch.Tensor:
    # print(predicted_values)
    _, T, _ = rewards.shape
    advantages = torch.zeros_like(rewards)
    
    advantages[:, -1] = rewards[:, -1] - predicted_values[:, -1]
    
    next_adv = advantages[:, -1]
    
    for i in range(T-2, -1, -1):
        delta = rewards[:, i] + (gamma) * predicted_values[:, i+1] - predicted_values[:, i]
        next_adv = delta + (gamma*lmbda) * next_adv
        advantages[:, i] = next_adv
    
    return advantages.reshape_as(rewards)

def collect_rollouts(
    envs: VectorEnv[Any, Any, Any], 
    policy: nn.Module, 
    value: nn.Module,
    discount_factor: float = 0.95,
    n_timesteps: int = 200,
    early_exit: bool = False
):
    """
    Collect trajectories using the old policy and return a tuple of
    observations, actions and rewards. Training will then shuffle and sample
    observations (states) and advantages (calculated from rewards) to train
    a new policy, which will then be used to collect more rollouts.
    
    :param envs:
        The set of vectorized environments from which to collect rollouts.
        
    :param policy:
        The policy (any `nn.Module`) that accepts a batch of observations and 
        returns a batch of actions
    
    :param value:
        The value estimator (any `nn.Module`) that accepts a batch of observations and
        returns a batch of reward estimates V(s_t)
    
    :param discount_factor:
        Defaults to 0.95. The amount to discount future returns. When calculating
        the target value.
        
    :param n_timesteps:
        Defaults to 200. The maximum timesteps to run episodes for. 
        Episode lengths will always be less than or equal to this number.
        
    :param early_exit:
        Defaults to `False`. If `True`, stop _all_ episodes if any episode 
        terminates or truncates. 
    """
    
    observations = []
    actions = []
    rewards = []
    terminated = []
    
    state, info = envs.reset(seed=12701)

    for _ in range(n_timesteps):
        observations.append(torch.tensor(state))
        
        # Takes a N,state_dim state, and returns a N,action_dim response
        action = policy(observations[-1]).detach().cpu()
        action_taken = torch.argmax(action, dim=-1)
        
        action_logprob = torch.amax(torch.log(action), dim=1, keepdim=True)
        actions.append(action_logprob)
        
        # step (transition) through the environment with the action
        # receiving the next observation, reward and if the episode has terminated or truncated
        new_state, reward, terminated, truncated, info = envs.step(
            action_taken.numpy()
        )

        if early_exit and (truncated or terminated):
            print("Early exiting!")
            break
        elif any(truncated):
            print("Truncating!")
            final_obs = torch.tensor([float(i) for i in info["final_observation"]])
            reward += discount_factor * value(final_obs) * torch.tensor(truncated)

        state = new_state
        rewards.append(torch.tensor(reward).unsqueeze(0).T)
    
    envs.close()
    
    # Stack list of rewards, actions, and observations to make a
    # (batch, T, M) tensor, where T is the timesteps and M is the 
    # dimension of the data.
    rewards = torch.stack(rewards, dim=1) # shape (batch, n_timesteps, 1)
    actions = torch.stack(actions, dim=1) # shape (batch, n_timesteps, 1)
    observations = torch.stack(observations, dim=1) # shape (batch, n_timesteps, state_dim)
    
    target_values = collect_target_values(rewards)
    predicted_values = value(observations)
    advantages = collect_advantages(rewards, predicted_values, gamma=discount_factor, lmbda=0.99)
    
    # Give back 5 tensors
    # containing information about the policy acting in the current environment.
    return observations, actions, rewards, predicted_values, target_values, advantages
